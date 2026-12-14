<div align="center">

<img src="assets/logo.svg" alt="Qwen4 Forge Logo" width="120" height="120" />

# Qwen4 Forge

**Single-Binary Rust Local AI Agent Workspace · 64K Context · 59.58–61.47 tok/s on 8 GB VRAM**

[![Engine](https://img.shields.io/badge/llama.cpp-b13097%20CUDA%2012.4-38bdf8?style=for-the-badge)](https://github.com/ggml-org/llama.cpp)
[![Model](https://img.shields.io/badge/Model-Qwen4--35B--A3B%20UD--Q3__K__XL-a855f7?style=for-the-badge)](#hardware--test-environment)
[![Throughput](https://img.shields.io/badge/Speed-59.58%20tok%2Fs%20%40%2064K-22d3ee?style=for-the-badge)](#benchmark-results)
[![Core](https://img.shields.io/badge/Core-Rust%20%2B%20Axum%20%2B%20QEE%20v1-818cf8?style=for-the-badge)](#architecture)

<br />

<img src="assets/banner.svg" alt="Qwen4 Forge Banner" width="100%" />

</div>

---

## Overview

**Qwen4 Forge** is a high-throughput local AI coding and agent workspace built in Rust (`qwen4.exe`) on top of `llama.cpp` (`b13097`, CUDA 12.4). It runs the **35B-parameter Mixture-of-Experts model (`Qwen4-35B-A3B-abliterated-UD-Q3_K_XL`, 30.88 GB)** at **59.58 tok/s (64K context)** and **61.47 tok/s (16K context)** on an **8 GB RTX 4060 Laptop GPU** and **24 GB DDR5 RAM** — a **2.34× (+134%) speedup** over the original `26.29 tok/s` baseline.

| Metric | Original Baseline | Optimized 64K (Default) | Optimized 16K (Peak) |
| :--- | :---: | :---: | :---: |
| **Context Window (`-c`)** | `65,536` (`64K`) | **`65,536` (`64K`)** | `16,384` (`16K`) |
| **Steady-State Decode (`tok/s`)** | `26.29 tok/s` | **`59.58 tok/s`** | **`61.47 tok/s`** |
| **Prompt Eval (`tok/s`)** | `~40 tok/s` | **`51.30 tok/s`** | `50.88 tok/s` |
| **GPU VRAM Used / Free** | `7,353 / 604 MiB` | **`7,658 / 299 MiB`** | `7,619 / 338 MiB` |
| **KV Cache Location** | VRAM / CPU fallback | **VRAM (`q4_0`, FlashAttn)** | VRAM (`q4_0`, FlashAttn) |
| **Speedup vs Baseline** | `1.00×` | **`2.27× (+127%)`** | **`2.34× (+134%)`** |

---

## Architecture

<div align="center">
  <img src="assets/architecture.svg" alt="Qwen4 Forge System Architecture" width="100%" />
</div>

---

## Intelligence & Context Stack

<div align="center">
  <img src="assets/intelligence_stack.svg" alt="Qwen4 Forge Intelligence and Context Stack" width="100%" />
</div>

| Layer | Component | What It Does |
| :--- | :--- | :--- |
| **Architecture Memory** | **Graphify** (`graphify-mcp`) | Whole-project dependency graph, subsystem communities, and impact paths (`query_graph`, `get_node`, `get_neighbors`, `get_community`, `affected`) cached in `qee_tool_cache` and triggered automatically by QEE on `[QEE_SEMANTIC_LOOP]`. |
| **Live Code Intelligence** | **Serena** (`serena`) | Symbol-level navigation and editing (`find_symbol`, `find_referencing_symbols`, `get_symbols_overview`, `replace_symbol_body`, `rename_symbol`). Automatically scoped to `--project <root>` by `Qee::init()`. |
| **Context Optimization** | **Context-Mode + Auto-Compactor + Spill** | `context-mode` (`ctx_execute`, `ctx_search`), **`>4,500` char** read hints (`[QEE_HINT]`), **`75%`** context auto-compaction (`12`-msg summarizer + SQLite `prefix_summaries`), and byte-identical `tool_<sha256>.txt` spill. |
| **Execution & Guardrails** | **QEE v1** (`src/qee.rs`) | Multiplexes `terminal`, `serena`, `graphify`, and `context-mode` over `/mcp`; blocks repeated failing retries (`qee_failure_memory`) and edit→fail loops. |

---

## Deep Dive: How MTP & MoE Cache Sharing Hit ~60 tok/s

Running a **30.88 GB** MoE model (`40` layers) on an **8 GB VRAM** laptop GPU requires splitting layers between GDDR6 (`256 GB/s`) and host DDR5 (`~50–60 GB/s`). Naive offloading stalls on PCIe 4.0 x8 transfers. **Qwen4 Forge** eliminates those stalls using four coordinated mechanisms:

<div align="center">
  <img src="assets/moe_hybrid_pipeline.svg" alt="MTP and MoE Hybrid Cache Pipeline" width="100%" />
</div>

### 1. MTP Speculative Decoding (`--spec-type draft-mtp`)
- **What MTP does:** `Qwen4-35B-A3B` includes native **Multi-Token Prediction (MTP)** heads. Instead of generating 1 token per forward pass, the MTP draft head predicts up to `N` candidate tokens (`--spec-draft-n-max 10`, `--spec-draft-p-min 0.1`), and the main 35B model verifies all candidates in a **single parallel forward pass**.
- **Why `n-max = 10` is the sweet spot:**
  - `n-max = 8` caps accepted bursts too early on structured code (`56.53 tok/s`).
  - `n-max = 16` wastes verification compute on low-probability tail tokens (`26.17 tok/s` when paired with `share=1.0`).
  - `n-max = 10` delivers **5–8 accepted tokens per burst** (`59.58–61.47 tok/s` on deterministic code).
- **Important nuance (Code vs. High-Entropy Chat):** On deterministic code (`temperature = 0.0`), MTP acceptance reaches `70–85%` (`~60 tok/s`). On high-temperature creative chat (`temperature = 0.6–0.7`), acceptance drops to `22–41%`, yielding `~25–35 tok/s`.

### 2. MoE GPU Cache + CPU-Share (`--n-cpu-moe 36 --moe-cache-mib 1408 --moe-cache-cpu-share 0.8`)
- **The PCIe Stall Problem (`cpu-share = 0.0`):** Keeping 36 of 40 MoE layers in host RAM leaves 4 full MoE layers + a `1408 MiB` dynamic expert cache in VRAM. With `cpu-share = 0.0`, every expert cache miss **halts the GPU** to copy weights over PCIe 4.0 x8 (`30.99 tok/s`).
- **The Fix (`cpu-share = 0.8`):** `80%` of cache misses are evaluated **directly on the Ryzen CPU** in DDR5/L3 without touching PCIe, while `20%` of misses refresh the GPU cache so hot experts stay in `256 GB/s` GDDR6.
  - Moving `cpu-share` from `0.0 → 0.8` jumped throughput from **`30.99` to `61.47 tok/s`**.
  - Going too high (`0.85` or `1.0`) starves the GPU cache of updates and drops throughput back down (`27.43–37.70 tok/s`).

### 3. Physical-Core Decode Affinity (`-t 8 -tb 16`)
- The **AMD Ryzen 7 7435HS** has **8 physical cores / 16 SMT threads**.
- **Decode (`-t 8`):** CPU MoE evaluation is **DDR5 memory-bandwidth bound**, not ALU bound. Using all 16 SMT threads causes L1/L2 cache thrashing and memory-controller contention; locking decode to **8 physical cores** improved speed from `57.50` to **`61.47 tok/s`** (`+3.97 tok/s`).
- **Prompt Eval (`-tb 16`):** Prefill is compute-bound, so `-tb 16` keeps prompt processing at `~51 tok/s` (`~370+ tok/s` on cached prefixes).

### 4. VRAM KV Cache vs. `-NoKvOffload` & `-lm none` vs. `-lm mmap`
- **KV Cache in VRAM at 64K:** Previously, `src/proxy.rs` forced `-NoKvOffload` whenever `ctx >= 65536`, pushing KV cache to CPU and cutting speed to **`23.30 tok/s`**. By setting `MoeCacheMiB = 1408` and `UBatchSize = 512` with `q4_0` KV + Flash Attention (`-fa on`), the entire **64K KV cache fits in VRAM** (`7,658 / 8,188 MiB`, `299 MiB` free) at **`59.58 tok/s`**.
- **Memory Loading (`-lm none` vs `-lm mmap`):** On a `30.88 GB` model with `23.7 GiB` physical RAM, `-lm mmap` triggers constant random NVMe page faults during sparse expert routing (**`9.32 tok/s`**). Using `-lm none` lets Windows keep hot active experts resident in RAM (`59.58–61.47 tok/s`).
- **Headless Vision Default (`-NoVision`):** Skipping `mmproj-BF16.gguf` saves **`902 MB`** of host RAM. Pass `-WithVision` whenever multimodal image input is needed.

---

## Benchmark Results

<div align="center">
  <img src="assets/benchmark_chart.svg" alt="Qwen4-35B-A3B Benchmark Progression Chart" width="100%" />
</div>

### Hardware & Test Environment

| Component | Specification |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4060 Laptop GPU (`8,188 MiB` GDDR6, `~256 GB/s`) |
| **CPU** | AMD Ryzen 7 7435HS (`8` Physical Cores / `16` Threads, `3.1–4.5 GHz`) |
| **System RAM** | `24 GB` (`23.69 GiB` usable DDR5) |
| **Engine** | `ggml-org/llama.cpp` `b13097` (`win-cuda-12.4-x64`) |
| **Model** | `SC117/Qwen4-35B-A3B-abliterated-UD-Q3_K_XL` (`2` shards, `30.88 GB`) |
| **Benchmark Workload** | `32`-token warmup + `256`-token Rust BST coding prompt (`temp=0.0`, `q4_0` KV, `-fa on`, `-ub 512`) |

### 16K Context (`ctx = 16384`) Parameter Sweep

| `n-cpu-moe` | `moe-cache-mib` | `moe-cache-cpu-share` | `load-mode` | `threads` | `spec-draft-n-max` | Gen Speed | Prompt Speed | VRAM (Used / Free) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 36 | 1280 | `0.00` | `mmap` | 16 | 10 | `9.32 tok/s` | `5.35 tok/s` | `7146 / 811 MiB` |
| 36 | 1280 | `0.00` | `none` | 16 | 10 | `28.04 tok/s` | `39.83 tok/s` | `7170 / 787 MiB` |
| 35 | 1536 | `0.00` | `none` | 16 | 10 | `31.64 tok/s` | `43.37 tok/s` | `7759 / 198 MiB` |
| 36 | 1792 | `0.00` | `none` | 16 | 10 | `30.99 tok/s` | `39.76 tok/s` | `7730 / 227 MiB` |
| 36 | 1792 | `0.50` | `none` | 16 | 10 | `51.16 tok/s` | `46.74 tok/s` | `7650 / 307 MiB` |
| 36 | 1792 | `0.75` | `none` | 16 | 10 | `55.47 tok/s` | `43.90 tok/s` | `7735 / 222 MiB` |
| 36 | 1792 | `0.80` | `none` | 16 | 10 | `57.50 tok/s` | `47.05 tok/s` | `7522 / 435 MiB` |
| 36 | 1792 | `0.75` | `none` | 8 | 10 | `58.23 tok/s` | `46.26 tok/s` | `7529 / 428 MiB` |
| **36** | **1792** | **`0.80`** | **`none`** | **8** | **10** | **`61.47 tok/s`** | **`50.88 tok/s`** | **`7619 / 338 MiB`** |
| 36 | 1792 | `0.85` | `none` | 8 | 10 | `27.43 tok/s` | `51.55 tok/s` | `7566 / 391 MiB` |
| 36 | 2048 | `0.80` | `none` | 8 | 10 | `54.39 tok/s` | `50.34 tok/s` | `7847 / 110 MiB` |

### 64K Context (`ctx = 65536`) Parameter Sweep

| `n-cpu-moe` | `moe-cache-mib` | `moe-cache-cpu-share` | `-NoKvOffload` | `threads` | Gen Speed | Prompt Speed | VRAM (Used / Free) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 36 | 1792 | `0.80` | `True` (KV on CPU) | 8 | `23.30 tok/s` | `40.77 tok/s` | `7574 / 383 MiB` |
| 37 | 1792 | `0.80` | `False` (KV in VRAM) | 8 | `32.01 tok/s` | `48.08 tok/s` | `7619 / 338 MiB` |
| 36 | 1024 | `0.80` | `False` (KV in VRAM) | 8 | `44.86 tok/s` | `50.81 tok/s` | `7403 / 554 MiB` |
| 36 | 1536 | `0.80` | `False` (KV in VRAM) | 8 | `46.97 tok/s` | `48.79 tok/s` | `7716 / 241 MiB` |
| 36 | 1280 | `0.80` | `False` (KV in VRAM) | 8 | `57.34 tok/s` | `49.84 tok/s` | `7601 / 356 MiB` |
| **36** | **1408** | **`0.80`** | **`False` (KV in VRAM)** | **8** | **`59.58 tok/s`** | **`51.30 tok/s`** | **`7658 / 299 MiB`** |

---

## Key Workspace Features

### 1. Single-Binary Rust Core (`src/`)
- **`qwen4 proxy` (`src/proxy.rs`)**: OpenAI-compatible proxy on `127.0.0.1:8080` in front of `llama-server` (`127.0.0.1:8079`). Spills large tool outputs deterministically to `Qwen4_Workspace/tool_outputs/tool_<sha256>.txt` to keep `llama.cpp` prompt prefixes byte-identical and preserve KV cache, while auto-compacting older turns into SQLite (`WAL` + `FTS5`).
- **`QEE v1` (`src/qee.rs`)**: Rust Execution Control Layer & MCP Multiplexer with tool-call caching (`qee_tool_cache`), failure memory (`qee_failure_memory`), semantic loop detection (`QEE_LOOP_DETECTED` / `QEE_SEMANTIC_LOOP`), and task ledger verification (`/qee/stats`).
- **`qwen4 mcp` (`src/tools.rs`)**: Workspace-scoped MCP server over both stdio (`mcp_servers.json`) and HTTP (`http://127.0.0.1:8080/mcp`) with `list_files`, `read_file`, `git_status`, `write_file`, `run_command`, and `install_plugin`.
- **`qwen4 cli` (`src/cli.rs`)**: Interactive terminal agent with tool confirmation prompts, persistent session ledger, and slash commands (`/new`, `/compact`, `/search`, `/folder`, `/plugin`, `/plugins`, `/stats`, `/mcp`, `/exit`).

### 2. Enhanced Llama Chat WebUI (`src/addon.html`)
- **Sidebar Folder & Plugin Menus**: Switch projects or open the **Plugins** manager directly from the sidebar.
- **Automatic Working Directory Sync**: Selecting a folder updates `/api/folder` and syncs Llama Chat's native working directory picker.
- **Live Context Switcher**: Toggle `8K–1M` context sizes directly from the UI without forcing CPU KV offloading at `64K`.
- **Approve / Adjust Bar**: Floating quick-action bar above the composer when the model asks for confirmation.

### 3. Hardware-Guarded Supervisor (`run_qwen4_supervisor.ps1`)
- Runs preflight RAM/VRAM checks, optional SHA-256 shard verification, post-load VRAM & tensor audits, 64-token MTP acceptance checks, continuous CSV telemetry (`logs/telemetry_*.csv`), and 1-retry recovery on `CUDA_OOM`, `RAM_EXHAUSTION`, or `SSD_PAGING_PRESSURE`.

---

## Quick Start

### Prerequisites
- **Rust 1.82+** (`cargo`, `rustc`)
- **Windows x64 + NVIDIA GPU** (CUDA 12.4 `llama.cpp` `b13097` in `bin\llama-b13097\`)
- **Model Shards** matching `manifest.json` in the repository root (`*.gguf`, git-ignored)

### Commands

1. **Build the Rust binary** (also run automatically by the launcher):
   ```powershell
   cargo build --release
   ```
2. **Launch the full workspace** (`64K` context, `59.58 tok/s` tuned defaults, WebUI at `http://127.0.0.1:8080` + CLI):
   ```powershell
   .\launch_qwen4_workspace.ps1
   ```
   - Optional flags: `-WithVision` (loads `mmproj-BF16.gguf`), `-KeepWarm` (keeps `llama-server` on `:8079` after exit), `-Rebuild`.
3. **Run the supervisor startup & MTP audit only:**
   ```powershell
   .\run_qwen4_supervisor.ps1 -AuditOnly -SkipHash -SkipPreflightRam -FastBoot
   ```
4. **Stop all background services** (releases RAM and GPU VRAM):
   ```powershell
   .\stop_qwen4.ps1
   ```

---

## Repository Layout

| Path | Purpose |
| :--- | :--- |
| `src/main.rs` | CLI entrypoint dispatching `proxy`, `mcp`, and `cli` subcommands |
| `src/proxy.rs` | Axum HTTP proxy, SQLite FTS5 store, compactor, HTTP MCP, and UI addon injection |
| `src/qee.rs` | QEE v1 execution control layer, MCP multiplexer, tool cache, and loop guard |
| `src/tools.rs` | Sandboxed workspace tools, stdio MCP server, and 1-step GitHub plugin installer |
| `src/addon.html` | Llama Chat WebUI enhancement script (Folder/Plugins UI, working dir sync, Approve bar) |
| `launch_qwen4_workspace.ps1` | One-click launcher for engine, proxy, WebUI, and CLI |
| `run_qwen4_supervisor.ps1` | `llama-server` supervisor with audits, telemetry, and OOM recovery |
| `stop_qwen4.ps1` | Cleanly stops `llama-server`, `qwen4`, and supervisor processes |
| `manifest.json` | `llama.cpp` engine tag and GGUF model shard manifest |
| `models.ini` | Model router preset configuration |
| `mcp_servers.json` | MCP client configuration for `qwen4 mcp` |
| `assets/` | Project logo (`logo.svg`), hero banner (`banner.svg`), pipeline & benchmark charts, `.ico` icons |
