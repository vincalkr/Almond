# Almond Makefile — common development, desktop GUI, runtime packaging, and test commands.
# Usage: make [target]   (run `make` or `make help` to list targets)

.DEFAULT_GOAL := help
.PHONY: help \
	serve chat gui gui-browser monitor doctor stop \
	gui-check gui-build gui-build-shell gui-dev gui-install gui-install-build gui-uninstall gui-uninstall-full \
	runtime-pack runtime-pack-extras runtime-upload \
	build-engine bench tune quant fetch \
	test test-serve test-cli test-tools test-gui check-js check-i18n check

PY          ?= .venv/bin/python
MODEL       ?=
TAG         ?= runtime-0.1.0
RUNTIME_ID  ?= rocm10-gfx1100
RUNTIME_VER ?= 0.1.0
RUNTIME_LBL ?= ROCm 10.2 · RX 7900 XTX (gfx1100)
GPU_ARCH    ?= gfx1100
REPO        ?= vincalkr/Almond
OUT_DIR     ?= dist/runtime
BASE_URL    ?= https://github.com/$(REPO)/releases/download/$(TAG)

help: ## Show this help message
	@awk 'BEGIN {FS = ":.*?## "; printf "\nAlmond commands:\n\n"} \
		/^##@/ {printf "\n\033[1;33m%s\033[0m\n", substr($$0, 5); next} \
		/^[a-zA-Z0-9_-]+:.*?## / {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)
	@echo ""
	@echo "Variables: MODEL=... TAG=$(TAG) RUNTIME_ID=$(RUNTIME_ID) RUNTIME_VER=$(RUNTIME_VER)"
	@echo ""

##@ Run & Manage

serve: ## Start the Almond router on 127.0.0.1:8150
	./almond serve

chat: ## Start CLI chat (optional: MODEL=qwen4-35b-a3b)
	./almond $(if $(MODEL),-m $(MODEL),)

gui: ## Launch the repo desktop GUI (GTK3/WebKit2GTK)
	./almond-gui

gui-browser: ## Launch the repo GUI in browser mode
	./almond-gui --browser

monitor: ## Open live hardware/engine monitor TUI
	./almond --monitor

doctor: ## Check GPUs, binaries, ports, disk, and power-tune profiles
	./almond doctor

stop: ## Stop Almond server started from this folder
	./stop.sh

##@ Desktop App (Tauri Standalone)

gui-check: ## Check Tauri/Rust/Node/PyInstaller prerequisites
	./tools/gui/tauri/build.py --check

gui-build: ## Build standalone Tauri app (+ bundled almond-bridge sidecar)
	./tools/gui/tauri/build.py --mode standalone --yes

gui-build-shell: ## Build lightweight Tauri shell (uses ALMOND_HOME)
	./tools/gui/tauri/build.py --mode shell --yes

gui-dev: ## Start live Tauri development window
	./tools/gui/tauri/build.py --mode dev --yes

gui-install: ## Install already-built Tauri app for current user
	./tools/gui/install.sh --no-build

gui-install-build: ## Rebuild and install standalone Tauri app for current user
	./tools/gui/install.sh --build

gui-uninstall: ## Uninstall Tauri app (keeps chats, models, state, runtimes)
	./tools/gui/uninstall.sh

gui-uninstall-full: ## Uninstall Tauri app + GUI state + downloaded runtimes (keeps chats & models)
	./tools/gui/uninstall.sh --purge-state --purge-runtime

##@ Runtime Packaging & Releases

runtime-pack: ## Pack engines (main + qwen4), vision, configs, STT/TTS/MAI-UI into $(OUT_DIR)
	rm -rf $(OUT_DIR)
	$(PY) tools/gui/pack_runtime.py \
		--engine build-hip-fused/almond-engine \
		$(if $(wildcard build-qwen4/almond-engine),--engine-qwen4 build-qwen4/almond-engine,) \
		$(if $(wildcard build-vision/build/bin/almond-vision),--vision build-vision/build/bin/almond-vision,) \
		$(if $(wildcard build-vision-hy4/bin/almond-vision),--vision-hy4 build-vision-hy4/bin/almond-vision,) \
		--configs-from . \
		$(if $(wildcard third_party/whisper.cpp/build/bin/whisper-cli),--whisper,) \
		$(if $(wildcard third_party/piper-venv/lib),--piper,) \
		$(if $(wildcard build-llama-latest/build/bin/llama-server),--gui-agent,) \
		--id $(RUNTIME_ID) \
		--version $(RUNTIME_VER) \
		--label "$(RUNTIME_LBL)" \
		--gpu-arch $(GPU_ARCH) \
		--base-url $(BASE_URL) \
		--out-dir $(OUT_DIR)

runtime-pack-extras: ## Pack only optional modules (STT/Whisper, TTS/Piper, Computer-Use/MAI-UI)
	$(PY) tools/gui/pack_runtime.py \
		--extras-only \
		--whisper --piper --gui-agent \
		--id extras-linux-x64 \
		--version $(RUNTIME_VER) \
		--label "Optional Modules (STT, TTS, Computer-Use)" \
		--base-url $(BASE_URL) \
		--out-dir $(OUT_DIR)

runtime-upload: ## Upload $(OUT_DIR) archives + manifest to GitHub Release $(TAG)
	gh release upload $(TAG) --repo $(REPO) --clobber $(OUT_DIR)/*.tar.gz $(OUT_DIR)/runtime-manifest.json

##@ Engine & Tools

build-engine: ## Build ggml, almond-engine, and vision encoder (HIP)
	./build.sh

bench: ## Open quality benchmark TUI
	./almond-bench

tune: ## Run hardware/config audit & tuning tool
	./almond-tune

quant: ## Open quantization recipe TUI
	./almond-quant

fetch: ## Open Hugging Face GGUF fetcher TUI
	./almond-fetch

##@ Tests & Checks

test: ## Run full unit test suite (parallel)
	./almond test

test-serve: ## Run serve/ unit tests
	./almond test serve

test-cli: ## Run CLI unit tests
	./almond test cli

test-tools: ## Run tools/ unit tests
	./almond test tools

test-gui: ## Run GUI bridge, managers, glimmer, and Tauri builder tests
	$(PY) -m unittest tests.tools.test_gui_bridge tests.tools.test_managers tests.tools.test_tauri_builder tests.tools.test_version tests.serve.test_serve_glimmer

check-js: ## Syntax-check all GUI JavaScript modules
	node --check tools/gui/web/*.js

check-i18n: ## Verify key & placeholder parity across all 5 GUI locales
	@node --input-type=module -e 'import { LOCALES } from "./tools/gui/web/i18n.js"; const langs = Object.keys(LOCALES), enKeys = Object.keys(LOCALES.en); let bad = 0; for (const l of langs) { const keys = Object.keys(LOCALES[l]); if (enKeys.some(k => !(k in LOCALES[l])) || keys.some(k => !(k in LOCALES.en))) { console.log("KEY DIFF:", l); bad++; } for (const k of enKeys) { const a = (String(LOCALES.en[k]).match(/\{\w+\}/g) || []).sort().join(","); const b = (String(LOCALES[l][k]).match(/\{\w+\}/g) || []).sort().join(","); if (a !== b) { console.log("PLACEHOLDER DIFF:", l, k); bad++; } } } console.log("i18n OK:", langs.length, "locales x", enKeys.length, "keys"); if (bad) process.exit(1);'

check: check-js check-i18n test-gui ## Run JS syntax, i18n parity, and GUI/runtime unit tests
