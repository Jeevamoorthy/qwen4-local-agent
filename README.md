# Qwen4 Forge

**A fast, single-binary Rust local AI coding & agent workspace** powered by **Qwen4-35B-A3B** on `llama.cpp` (CUDA) with a 128K context window, KV-cache-safe auto-compaction, an enhanced Llama Chat WebUI, dual HTTP + stdio MCP servers, and a 1-step GitHub plugin manager.

---

## Architecture

```mermaid
flowchart TB
    User(["User"]) -->|"Browser (http://127.0.0.1:8080)"| WebUI["Llama Chat WebUI + src/addon.html"]
    User -->|"Terminal"| CLI["qwen4 cli (src/cli.rs)"]

    WebUI -->|"HTTP / Chat / Plugins / Folder"| Proxy["qwen4 proxy (src/proxy.rs :8080)"]
    CLI -->|"OpenAI API + Ledger"| Proxy
    CLI -->|"stdio JSON-RPC"| MCP["qwen4 mcp (src/tools.rs)"]

    subgraph RustCore["Single Binary: target/release/qwen4.exe"]
        Proxy --> KV["Deterministic Tool Spill (tool_<sha256>.txt)"]
        Proxy --> Compact["Auto-Compactor (SQLite WAL + FTS5)"]
        Proxy --> HttpMCP["HTTP MCP (/mcp)"]
        Proxy --> PM["1-Step GitHub Plugin Manager"]
        MCP --> PM
    end

    Proxy -->|"Upstream /v1/chat/completions"| Engine["llama-server.exe (:8079)"]
    Sup["run_qwen4_supervisor.ps1"] -->|"Preflight, MTP Audit & Recovery"| Engine

    subgraph Storage["Qwen4_Workspace/"]
        DB[("conversations.db (WAL + FTS5)")]
        Plugins["plugins/<name>/bin"]
        WS["Active Working Directory"]
    end

    Compact --> DB
    PM --> Plugins
    MCP --> WS
    HttpMCP --> WS
```

---

## Key Features

### 1. Single-Binary Rust Core (`src/`)
- **`qwen4 proxy` (`src/proxy.rs`)**: OpenAI-compatible proxy on `127.0.0.1:8080` in front of `llama-server` (`127.0.0.1:8079`). Spills large tool outputs deterministically to `Qwen4_Workspace/tool_outputs/tool_<sha256>.txt` to keep `llama.cpp` prompt prefixes byte-identical and preserve KV cache, while auto-compacting older turns into SQLite (`WAL` + `FTS5`).
- **`qwen4 mcp` (`src/tools.rs`)**: Workspace-scoped MCP server over both stdio (`mcp_servers.json`) and HTTP (`http://127.0.0.1:8080/mcp`):
  - **Read-only**: `list_files`, `read_file`, `git_status`
  - **Write / Exec**: `write_file`, `run_command`, `install_plugin`
- **`qwen4 cli` (`src/cli.rs`)**: Interactive terminal agent with tool confirmation prompts, persistent session ledger, and slash commands (`/new`, `/compact`, `/search`, `/folder`, `/plugin`, `/plugins`, `/stats`, `/mcp`, `/exit`).

### 2. Enhanced Llama Chat WebUI (`src/addon.html`)
- **Sidebar Folder & Plugin Menus**: Switch projects or open the **Plugins** manager directly from the sidebar.
- **Automatic Working Directory Sync**: Selecting a folder updates `/api/folder` and automatically applies it to Llama Chat's native working directory picker (`Choose working directory`) below the message box.
- **Slash Command Integration**: Installed plugins appear in the `/` picker and expand with their `bin` path and `SKILL.md` / `README.md` instructions.
- **Approve / Adjust Bar**: Floating quick-action bar appears above the composer when the model asks for confirmation.

### 3. 128K Hardware-Guarded Inference (`run_qwen4_supervisor.ps1`)
- Runs **Qwen4-35B-A3B-abliterated** (`UD-Q2_K_XL` 2-shard GGUF) on `llama.cpp` (`b13097`, Windows CUDA 12.4) with MTP speculative drafting (`draft-mtp`, `spec-draft-n-max=2`), Flash Attention, and `q4_0` KV cache.
- Performs preflight RAM/VRAM checks, optional SHA-256 shard verification, post-load VRAM & tensor audits, 64-token MTP acceptance checks, continuous CSV telemetry (`logs/`), and 1-retry recovery on `CUDA_OOM`, `RAM_EXHAUSTION`, or `SSD_PAGING_PRESSURE`.

---

## Prerequisites

- **Rust 1.82+** (`cargo`, `rustc`)
- **Windows x64 + NVIDIA GPU** (CUDA 12.4 `llama.cpp` `b13097` in `bin\llama-b13097\`)
- **Model Shards** matching `manifest.json` in the repository root (`*.gguf`, git-ignored)

---

## Quick Start

1. **Build the Rust binary** (also run automatically by the launcher):
   ```powershell
   cargo build --release
   ```
2. **Launch the full workspace** (starts `llama-server` on `:8079`, `qwen4 proxy` on `:8080`, opens the WebUI, and attaches `qwen4 cli`):
   ```powershell
   .\launch_qwen4_workspace.ps1
   ```
3. **Stop all background services** (releases RAM and GPU VRAM):
   ```powershell
   .\stop_qwen4.ps1
   ```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `src/main.rs` | CLI entrypoint dispatching `proxy`, `mcp`, and `cli` subcommands |
| `src/proxy.rs` | Axum HTTP proxy, SQLite FTS5 store, compactor, HTTP MCP, and UI addon injection |
| `src/tools.rs` | Sandboxed workspace tools, stdio MCP server, and 1-step GitHub plugin installer |
| `src/cli.rs` | Interactive terminal agent client |
| `src/addon.html` | Llama Chat WebUI enhancement script (Folder/Plugins UI, working dir sync, Approve bar) |
| `launch_qwen4_workspace.ps1` | One-click launcher for engine, proxy, WebUI, and CLI |
| `run_qwen4_supervisor.ps1` | `llama-server` supervisor with audits, telemetry, and OOM recovery |
| `stop_qwen4.ps1` | Cleanly stops `llama-server`, `qwen4`, and supervisor processes |
| `manifest.json` | `llama.cpp` engine tag and GGUF model shard manifest |
| `mcp_servers.json` | MCP client configuration for `qwen4 mcp` |
| `assets/` | Start and stop `.ico` icons for Windows Desktop shortcuts |
