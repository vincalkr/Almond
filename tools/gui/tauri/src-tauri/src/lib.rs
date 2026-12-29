use std::io::{BufRead, BufReader};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Mutex;
use tauri::{Manager, RunEvent};

struct BridgeState(Mutex<Option<Child>>);

impl BridgeState {
    fn kill_child(&self) {
        if let Ok(mut guard) = self.0.lock() {
            if let Some(mut child) = guard.take() {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }
}

/// Locate the Almond bridge executable (bundled sidecar next to binary, or repo `almond-gui`).
fn find_bridge_command() -> Option<Command> {
    if let Ok(explicit) = std::env::var("ALMOND_BRIDGE_BIN") {
        let p = PathBuf::from(explicit);
        if p.is_file() {
            let mut cmd = Command::new(p);
            cmd.args(["--no-window", "--no-start"]);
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
                    cmd.args(["--no-window", "--no-start"]);
                    return Some(cmd);
                }
            }
        }
    }

    if let Ok(home) = std::env::var("ALMOND_HOME") {
        let launcher = PathBuf::from(home).join("almond-gui");
        if launcher.is_file() {
            let mut cmd = Command::new(launcher);
            cmd.args(["--no-window", "--no-start"]);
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
    let bridge_state = BridgeState(Mutex::new(None));

    tauri::Builder::default()
        .manage(bridge_state)
        .setup(|app| {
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
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building Almond Desktop")
        .run(|app_handle, event| {
            if matches!(event, RunEvent::Exit | RunEvent::ExitRequested { .. }) {
                app_handle.state::<BridgeState>().kill_child();
            }
        });
}
