use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};
use tauri::{LogicalSize, Manager, RunEvent, Size, WindowEvent};

struct BridgeState(Mutex<Option<Child>>);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SavedWindowState {
    width: Option<u32>,
    height: Option<u32>,
    maximized: bool,
    fullscreen: bool,
}

impl Default for SavedWindowState {
    fn default() -> Self {
        Self {
            width: None,
            height: None,
            maximized: false,
            fullscreen: false,
        }
    }
}

struct WindowStateCache {
    state: Mutex<SavedWindowState>,
    ready: AtomicBool,
    ready_at: Mutex<Option<Instant>>,
    expecting_max: AtomicBool,
    expecting_full: AtomicBool,
}

fn state_file_path() -> Option<PathBuf> {
    #[cfg(windows)]
    {
        if let Ok(base) = std::env::var("LOCALAPPDATA") {
            if !base.is_empty() {
                return Some(PathBuf::from(base).join("almond").join("gui-window.json"));
            }
        }
        None
    }
    #[cfg(not(windows))]
    {
        if let Ok(xdg) = std::env::var("XDG_STATE_HOME") {
            if !xdg.is_empty() {
                return Some(PathBuf::from(xdg).join("almond").join("gui-window.json"));
            }
        }
        let home = std::env::var("HOME").ok()?;
        if home.is_empty() {
            return None;
        }
        Some(
            PathBuf::from(home)
                .join(".local")
                .join("state")
                .join("almond")
                .join("gui-window.json"),
        )
    }
}

fn parse_json_u32(text: &str, key: &str) -> Option<u32> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = text[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().ok()
}

fn parse_json_bool(text: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{key}\"");
    let pos = text.find(&needle)?;
    let rest = text[pos + needle.len()..].trim_start();
    let rest = rest.strip_prefix(':')?.trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

fn load_window_state(path: &Path) -> SavedWindowState {
    let Ok(text) = fs::read_to_string(path) else {
        return SavedWindowState::default();
    };
    let width = parse_json_u32(&text, "width").filter(|&w| w >= 640);
    let height = parse_json_u32(&text, "height").filter(|&h| h >= 480);
    let maximized = parse_json_bool(&text, "maximized").unwrap_or(false);
    let fullscreen = parse_json_bool(&text, "fullscreen").unwrap_or(false);
    SavedWindowState {
        width,
        height,
        maximized,
        fullscreen,
    }
}

fn format_window_state(st: SavedWindowState) -> String {
    let w = st.width.unwrap_or(1360);
    let h = st.height.unwrap_or(860);
    format!(
        "{{\n  \"width\": {w},\n  \"height\": {h},\n  \"maximized\": {},\n  \"fullscreen\": {}\n}}\n",
        st.maximized, st.fullscreen
    )
}

fn save_window_state(path: &Path, st: SavedWindowState) {
    if let Some(parent) = path.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("json.tmp");
    if fs::write(&tmp, format_window_state(st)).is_ok() {
        let _ = fs::rename(&tmp, path);
    }
}

fn capture_and_save(win: &tauri::WebviewWindow, cache: &WindowStateCache) {
    if !cache.ready.load(Ordering::Acquire) {
        return;
    }
    let is_max = win.is_maximized().unwrap_or(false);
    let is_full = win.is_fullscreen().unwrap_or(false);
    if is_max {
        cache.expecting_max.store(false, Ordering::Release);
    }
    if is_full {
        cache.expecting_full.store(false, Ordering::Release);
    }
    let within_grace = cache
        .ready_at
        .lock()
        .ok()
        .and_then(|g| *g)
        .map(|t| t.elapsed() < Duration::from_millis(1500))
        .unwrap_or(false);
    if within_grace {
        // Ignore early WM configure events fired before async maximize/fullscreen settles.
        if (cache.expecting_max.load(Ordering::Acquire) && !is_max)
            || (cache.expecting_full.load(Ordering::Acquire) && !is_full)
        {
            return;
        }
    }
    let snapshot = {
        let Ok(mut guard) = cache.state.lock() else {
            return;
        };
        guard.maximized = is_max;
        guard.fullscreen = is_full;
        if !is_max && !is_full {
            if let Ok(phys) = win.inner_size() {
                let scale = win.scale_factor().unwrap_or(1.0);
                let logical: LogicalSize<f64> = phys.to_logical(scale);
                let lw = logical.width.round() as u32;
                let lh = logical.height.round() as u32;
                if lw >= 640 && lh >= 480 {
                    guard.width = Some(lw);
                    guard.height = Some(lh);
                }
            }
        }
        *guard
    };
    if let Some(path) = state_file_path() {
        save_window_state(&path, snapshot);
    }
}

impl BridgeState {
    fn stop_child(&self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(mut child) = guard.take() {
                #[cfg(unix)]
                {
                    // Send SIGTERM so almond-bridge runs its finally block and cleanly stops any started router/engine.
                    let pid = child.id().to_string();
                    let _ = Command::new("kill").args(["-TERM", &pid]).status();
                    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
                    while std::time::Instant::now() < deadline {
                        if let Ok(Some(_)) = child.try_wait() {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_millis(100));
                    }
                }
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// Locate the Almond bridge executable (bundled sidecar next to binary, or repo `almond-gui`).
/// Does NOT pass `--no-start`: almond-bridge respects the GUI's `auto_start_router` setting and
/// automatically skips launching a local router when connecting to a remote host or when no local
/// `tools/cli/launch.py` exists.
fn find_bridge_command() -> Option<Command> {
    if let Ok(explicit) = std::env::var("ALMOND_BRIDGE_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            let mut cmd = Command::new(p);
            cmd.arg("--no-window");
            return Some(cmd);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidates = [
                dir.join("almond-bridge"),
                dir.join("almond-bridge.exe"),
                dir.join("binaries").join("almond-bridge"),
            ];
            for c in candidates {
                if c.is_file() {
                    let mut cmd = Command::new(c);
                    cmd.arg("--no-window");
                    return Some(cmd);
                }
            }
        }
    }

    if let Ok(home) = std::env::var("ALMOND_HOME") {
        let launcher = PathBuf::from(home).join("almond-gui");
        if launcher.is_file() {
            let mut cmd = Command::new(launcher);
            cmd.arg("--no-window");
            return Some(cmd);
        }
    }

    None
}

fn spawn_bridge() -> Result<(Child, String), String> {
    let mut cmd = find_bridge_command()
        .ok_or_else(|| "almond-bridge not found (set ALMOND_BRIDGE_BIN or ALMOND_HOME)".to_string())?;
    cmd.stdout(Stdio::piped()).stderr(Stdio::inherit());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to launch almond-bridge: {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "failed to capture almond-bridge stdout".to_string())?;

    let mut reader = BufReader::new(stdout);
    let mut first_line = String::new();
    reader
        .read_line(&mut first_line)
        .map_err(|e| format!("failed to read bridge URL: {e}"))?;
    let url = first_line.trim().to_string();
    if !url.starts_with("http://127.0.0.1:") {
        let _ = child.kill();
        let _ = child.wait();
        return Err(format!("unexpected bridge output: {url:?}"));
    }
    Ok((child, url))
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let initial_win_state = state_file_path()
        .map(|p| load_window_state(&p))
        .unwrap_or_default();
    let bridge_state = BridgeState(Mutex::new(None));
    let win_cache = WindowStateCache {
        state: Mutex::new(initial_win_state),
        ready: AtomicBool::new(false),
        ready_at: Mutex::new(None),
        expecting_max: AtomicBool::new(initial_win_state.maximized && !initial_win_state.fullscreen),
        expecting_full: AtomicBool::new(initial_win_state.fullscreen),
    };

    tauri::Builder::default()
        .manage(bridge_state)
        .manage(win_cache)
        .setup(move |app| {
            if let Some(win) = app.get_webview_window("main") {
                if let (Some(w), Some(h)) = (initial_win_state.width, initial_win_state.height) {
                    let _ = win.set_size(Size::Logical(LogicalSize {
                        width: f64::from(w),
                        height: f64::from(h),
                    }));
                }
                if initial_win_state.fullscreen {
                    let _ = win.set_fullscreen(true);
                } else if initial_win_state.maximized {
                    let _ = win.maximize();
                }
            }
            let (child, url_str) = spawn_bridge()?;
            let parsed = url::Url::parse(&url_str)
                .map_err(|e| format!("invalid bridge URL '{url_str}': {e}"))?;
            if let Ok(mut guard) = app.state::<BridgeState>().0.lock() {
                *guard = Some(child);
            }
            if let Some(win) = app.get_webview_window("main") {
                win.navigate(parsed)
                    .map_err(|e| format!("failed to navigate to bridge URL: {e}"))?;
            }
            let cache = app.state::<WindowStateCache>();
            if let Ok(mut g) = cache.ready_at.lock() {
                *g = Some(Instant::now());
            }
            cache.ready.store(true, Ordering::Release);
            Ok(())
        })
        .on_window_event(|win, event| match event {
            WindowEvent::Resized(_) | WindowEvent::CloseRequested { .. } => {
                if let Some(wv) = win.app_handle().get_webview_window(win.label()) {
                    capture_and_save(&wv, win.app_handle().state::<WindowStateCache>().inner());
                }
            }
            _ => {}
        })
        .build(tauri::generate_context!())
        .expect("error while building Almond Desktop")
        .run(|app_handle, event| {
            if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
                if let Some(wv) = app_handle.get_webview_window("main") {
                    capture_and_save(&wv, app_handle.state::<WindowStateCache>().inner());
                }
                app_handle.state::<BridgeState>().stop_child();
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_window_state_json() {
        let st = SavedWindowState {
            width: Some(1520),
            height: Some(940),
            maximized: true,
            fullscreen: false,
        };
        let txt = format_window_state(st);
        let dir = std::env::temp_dir().join(format!("almond-win-state-{}", std::process::id()));
        let p = dir.join("gui-window.json");
        save_window_state(&p, st);
        let loaded = load_window_state(&p);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(loaded, st, "raw json: {txt}");
    }

    #[test]
    fn parses_legacy_gtk_format_without_fullscreen() {
        let dir = std::env::temp_dir().join(format!("almond-win-legacy-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("gui-window.json");
        fs::write(&p, "{\n  \"width\": 1280,\n  \"height\": 720,\n  \"maximized\": true\n}").unwrap();
        let loaded = load_window_state(&p);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(
            loaded,
            SavedWindowState {
                width: Some(1280),
                height: Some(720),
                maximized: true,
                fullscreen: false,
            }
        );
    }

    #[test]
    fn ignores_tiny_dimensions() {
        let dir = std::env::temp_dir().join(format!("almond-win-tiny-{}", std::process::id()));
        let _ = fs::create_dir_all(&dir);
        let p = dir.join("gui-window.json");
        fs::write(&p, "{\"width\": 100, \"height\": 200, \"maximized\": false}").unwrap();
        let loaded = load_window_state(&p);
        let _ = fs::remove_dir_all(&dir);
        assert_eq!(loaded.width, None);
        assert_eq!(loaded.height, None);
    }
}
