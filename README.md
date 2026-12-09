# Qwen4 Local Agent Workspace

A self-hosted, 128K-context local AI coding & automation workspace powered by **Qwen4-35B-A3B** on `llama.cpp` (CUDA), wrapped with an auto-compacting OpenAI-compatible proxy, a customized Llama Chat WebUI, an HTTP + stdio MCP server, and a 1-step GitHub plugin manager.

---

## Architecture

```mermaid
flowchart TB
    User(["User"]) -->|"Browser (http://127.0.0.1:8080)"| WebUI["Llama Chat WebUI + LLAMA_CHAT_ADDON"]
    User -->|"Terminal"| CLI["qwen4_cli.py"]

    WebUI -->|"HTTP / Chat / Plugins / MCP"| Proxy["compacting_proxy.py (127.0.0.1:8080)"]
    CLI -->|"OpenAI API + Ledger"| Proxy
    CLI -->|"stdio JSON-RPC"| MCP["mcp_terminal_server.py"]

    subgraph ProxyCore["Proxy & Persistence Layer"]
        Proxy --> KV["Deterministic Tool Spill (tool_<sha256>.txt)"]
        Proxy --> Compact["Auto-Compactor (75% trigger -> FTS5 + SQLite WAL)"]
        Proxy --> PM["plugin_manager.py (Git / Release Binaries)"]
        Proxy --> HttpMCP["HTTP MCP (/mcp: tools + prompts)"]
    end

    Proxy -->|"Upstream /v1/chat/completions"| Engine["llama-server.exe (127.0.0.1:8079)"]
    Sup["run_qwen4_supervisor.ps1"] -->|"Preflight, MTP Audit & Recovery"| Engine

    subgraph Storage["Qwen4_Workspace/"]
        DB[("conversations.db (WAL + FTS5)")]
        Plugins["plugins/<name>/bin"]
        WS["Active Workspace Folder"]
    end

    Compact --> DB
    PM --> Plugins
    MCP --> WS
    HttpMCP --> WS
```

---

## What It Can Do

### 1. 128K Local Inference with Hardware Guardrails (`run_qwen4_supervisor.ps1`)
- Runs **Qwen4-35B-A3B-abliterated** (`UD-Q2_K_XL` 2-shard GGUF) with multimodal vision (`mmproj-BF16.gguf`) and MTP speculative drafting (`draft-mtp`, `spec-draft-n-max=2`).
- Tuned for 8 GB VRAM + host RAM (`-CtxSize 131072`, `-NCpuMoe 37`, `-MoeCacheMiB 768`, `q4_0` KV cache, Flash Attention).
- Performs preflight RAM/VRAM checks, optional SHA-256 shard verification, post-load VRAM/tensor audits, 64-token MTP acceptance checks, continuous CSV telemetry (`logs/telemetry_*.csv`), and automatic 1-retry recovery for `CUDA_OOM`, `RAM_EXHAUSTION`, or `SSD_PAGING_PRESSURE`.

### 2. KV-Cache-Safe Auto-Compacting Proxy (`compacting_proxy.py`)
- **Preserves `llama.cpp` KV Cache**: Large tool outputs (`> 6000` chars) are spilled deterministically to `Qwen4_Workspace/tool_outputs/tool_<sha256>.txt` so historical messages stay byte-for-byte identical across turns.
- **Auto-Compaction**: Monitors token usage against `CTX_SIZE` (`131072`, triggering at 75%) and summarizes older segments hierarchically while keeping recent tool-call/result pairs intact.
- **Persistent Memory**: Stores sessions, messages, summaries, and an idempotent tool-execution ledger in SQLite (`WAL` + `FTS5`) with `/search`, `/sessions`, and `/compact`.

### 3. Enhanced Llama Chat WebUI (`LLAMA_CHAT_ADDON`)
- **Left-Bar Plugins Page**: Install any GitHub plugin in one click from the sidebar (**Plugins**), view detected manifests/binaries, copy paths, or remove plugins.
- **Left-Bar & Dock Folder Picker**: Switch the active workspace folder (`Qwen4_Workspace/workspace` or any project folder) on the fly.
- **Slash Command Integration (`/plugin`)**: Installed plugins automatically appear in the `/` command picker and expand with their `bin` path and `SKILL.md` / `README.md` instructions when sent.
- **Approve / Adjust Slide-Up Bar**: Detects when the assistant asks for approval/confirmation and pops up a floating **Approve** / **Adjust...** bar above the composer.
- **Strict Git Plugin Rule**: Automatically instructs the model to call `install_plugin` in one step when given a GitHub URL instead of browsing files across multiple turns.

### 4. Scoped MCP Tools & 1-Step Plugin Manager (`mcp_terminal_server.py`, `plugin_manager.py`)
- **Read-Only Tools** (auto-approved): `list_files`, `read_file`, `git_status`.
- **Write/Exec Tools** (confirmation-gated, secret-stripped env): `write_file`, `run_command` (120s timeout), `install_plugin`.
- **Dual MCP Transport**: Available over stdio via `mcp_terminal_server.py` (`qwen4_cli.py`) and over HTTP at `http://127.0.0.1:8080/mcp` (exposing both `tools/*` and `prompts/*`).
- **Smart Plugin Installer**: Clones via `git` (or GitHub ZIP fallback), creates isolated Python `.venv`s for `requirements.txt` / `pyproject.toml`, or downloads prebuilt Windows `x86_64` release `.zip` binaries into `Qwen4_Workspace/plugins/<name>/bin/`.

---

## Quick Start

1. **Launch the full workspace** (starts `llama-server` on `:8079`, `compacting_proxy.py` on `:8080`, opens the WebUI, and launches `qwen4_cli.py`):
   ```powershell
   .\launch_qwen4_workspace.ps1
   ```
2. **Stop all background services** (releases RAM & GPU VRAM):
   ```powershell
   .\stop_qwen4.ps1
   ```

### Terminal CLI Commands (`qwen4_cli.py`)
| Command | Action |
| :--- | :--- |
| `/new` | Start a new session (preserves `project_memory/`) |
| `/compact` | Manually compact the current conversation |
| `/search <query>` | Full-text search across past sessions (SQLite FTS5) |
| `/folder [path]` | View or change the active workspace folder |
| `/plugin <git-url>` | Clone & set up a GitHub plugin in one step |
| `/plugins` | List installed plugins |
| `/stats` | Show proxy & upstream `/health` status |
| `/mcp` | List available MCP tools |
| `/exit` | Exit CLI and clean up services |

---

## Repository Layout

| File | Purpose |
| :--- | :--- |
| `launch_qwen4_workspace.ps1` | One-click launcher for engine, proxy, WebUI, and CLI |
| `run_qwen4_supervisor.ps1` | `llama-server` supervisor with audits, telemetry, and OOM recovery |
| `stop_qwen4.ps1` | Cleanly stops model, proxy, and supervisor processes |
| `compacting_proxy.py` | OpenAI proxy, SQLite FTS5 store, compactor, HTTP MCP, and WebUI addon |
| `qwen4_cli.py` | Terminal agent CLI with confirmation prompts and tool ledger |
| `mcp_terminal_server.py` | Workspace-scoped stdio MCP server |
| `plugin_manager.py` | GitHub repo + Python venv / Windows release binary installer |
| `manifest.json` | Engine (`llama.cpp` tag) and GGUF shard manifest |
| `mcp_servers.json` | MCP client configuration for the terminal server |
