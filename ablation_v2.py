#!/usr/bin/env python3
"""
Controlled Empirical Bounds Benchmark (H1, H2, H4) for Qwen4-35B-A3B on llama.cpp b13097.
Measures minimum achievable RAM and maximum achievable tok/s with zero capability loss:
  1. H1_mmap_trim: -lm mmap --lazy-mode on + Win32 EmptyWorkingSet trim (with & without mmproj)
  2. H2_mtp3: -lm dio + MTP n-max=3 (untested midpoint)
  3. H2_dflash2_mmap: -lm mmap --lazy-mode on + EmptyWorkingSet + DFlash2 parallel 8-token drafter
  4. H2_dflash2_dio: -lm dio + DFlash2 parallel 8-token drafter
  5. H4_cache1280: -lm dio + --moe-cache-mib 1280 + MTP n-max=2
"""
import ctypes
import json
import os
import subprocess
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
SERVER_EXE = os.path.join(ROOT, "bin", "llama-b13097", "llama-server.exe")
MODEL_PATH = os.path.join(ROOT, "Qwen4-35B-A3B-abliterated-UD-Q2_K_XL-00001-of-00002.gguf")
DFLASH2_PATH = os.path.join(ROOT, "Qwen4-35B-A3B-DFlash2-BF16.gguf")
MMPROJ_PATH = os.path.join(ROOT, "mmproj-BF16.gguf")
OUT_MD = os.path.join(ROOT, "Qwen4_Workspace", "logs", "ablation_v2_results.md")
PORT = 8090
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

PROCESS_SET_QUOTA = 0x0100
PROCESS_QUERY_INFORMATION = 0x0400


class MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def trim_process_working_set(pid: int) -> bool:
    h = ctypes.windll.kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_QUERY_INFORMATION, False, pid)
    if not h:
        return False
    try:
        return bool(ctypes.windll.psapi.EmptyWorkingSet(h))
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


def get_ram_gb() -> tuple[float, float]:
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round((m.ullTotalPhys - m.ullAvailPhys) / 1024**3, 2), round(m.ullAvailPhys / 1024**3, 2)


def get_vram_free_mib() -> int:
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True).strip()
    return int(out.splitlines()[0].strip())


def get_proc_mem_gib(pid: int) -> tuple[float, float]:
    cmd = f"(Get-Process -Id {pid} | Select-Object PrivateMemorySize64,WorkingSet64 | ConvertTo-Json)"
    d = json.loads(subprocess.check_output(["powershell", "-NoProfile", "-Command", cmd], text=True))
    return round(d["PrivateMemorySize64"] / 1024**3, 2), round(d["WorkingSet64"] / 1024**3, 2)


def post_chat(prompt: str, max_tokens: int = 256) -> dict:
    payload = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.0, "reasoning_budget": 0, "stream": False}
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), headers={"Content-Type": "application/json"})
    with OPENER.open(req, timeout=240) as r:
        return json.loads(r.read().decode("utf-8"))


def get_metrics() -> dict:
    with OPENER.open(f"http://127.0.0.1:{PORT}/metrics", timeout=10) as r:
        txt = r.read().decode("utf-8", errors="ignore")
    vals = {}
    for line in txt.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        for k in ("spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total"):
            if k in line:
                vals[k] = float(line.split()[-1])
    return vals


def run_config(name: str, extra_args: list[str], do_trim: bool = False) -> dict:
    pre_vram = get_vram_free_mib()
    base_args = [
        SERVER_EXE, "-m", MODEL_PATH,
        "--host", "127.0.0.1", "--port", str(PORT),
        "-np", "1", "--metrics", "-ngl", "99",
        "--n-cpu-moe", "35",
        "-fa", "on", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--no-context-shift", "--no-reasoning-preserve", "--reasoning-budget", "0",
        "--cache-ram", "128",
        "-c", "65536", "-b", "1024", "-ub", "256", "-t", "8",
    ]
    proc = subprocess.Popen(base_args + extra_args, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 180
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                return {"name": name, "error": f"exited {proc.returncode}: {err[-300:]}"}
            try:
                with OPENER.open(f"http://127.0.0.1:{PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(1.5)
        if not ready:
            return {"name": name, "error": "timeout waiting for /health"}

        if do_trim:
            trim_process_working_set(proc.pid)
            time.sleep(1.0)

        c_res = post_chat("Write ONLY a Python function `def merge_intervals(intervals):` that merges overlapping [start, end] pairs and returns them sorted. No markdown.", max_tokens=300)
        code = c_res["choices"][0]["message"].get("content", "").replace("```python", "").replace("```", "").strip()
        ns = {}
        coding_ok = False
        try:
            exec(code, ns)
            assert ns["merge_intervals"]([[1, 3], [2, 6], [8, 10], [15, 18]]) == [[1, 6], [8, 10], [15, 18]]
            coding_ok = True
        except Exception:
            coding_ok = False

        if do_trim:
            trim_process_working_set(proc.pid)

        g_res = post_chat("Explain Mixture-of-Experts routing, KV cache quantization, and speculative decoding in 6 concise numbered technical points.", max_tokens=256)
        timings = g_res.get("timings", {})
        met = get_metrics()
        drafts = met.get("spec_decode_num_draft_tokens_total", 0.0)
        acc = met.get("spec_decode_num_accepted_tokens_total", 0.0)
        acc_pct = round((acc / drafts) * 100.0, 1) if drafts > 0 else 0.0

        post_vram = get_vram_free_mib()
        ram_used, ram_avail = get_ram_gb()
        priv_gb, ws_gb = get_proc_mem_gib(proc.pid)
        return {
            "name": name, "coding_ok": coding_ok,
            "decode_tps": round(timings.get("predicted_per_second", 0.0), 2),
            "prefill_tps": round(timings.get("prompt_per_second", 0.0), 2),
            "mtp_acc_pct": acc_pct, "vram_mib": pre_vram - post_vram,
            "sys_ram_used_gb": ram_used, "sys_ram_avail_gb": ram_avail,
            "proc_priv_gb": priv_gb, "proc_ws_gb": ws_gb,
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()
        time.sleep(2.5)


def main():
    configs = [
        ("H1a: mmap + lazy=on + EmptyWorkingSet + mmproj", ["-lm", "mmap", "-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on", "--moe-cache-mib", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2", "--mmproj", MMPROJ_PATH, "--no-mmproj-offload"], True),
        ("H1b: H1a + NoVision (no mmproj)", ["-lm", "mmap", "-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on", "--moe-cache-mib", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], True),
        ("H2a: dio + MTP n-max=3", ["-lm", "dio", "-ot", "per_layer_token_embd=CPU", "--moe-cache-mib", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "3"], False),
        ("H2b: dio + DFlash2 (parallel 8-tok drafter)", ["-lm", "dio", "-ot", "per_layer_token_embd=CPU", "--moe-cache-mib", "1024", "-md", DFLASH2_PATH, "--spec-type", "draft-dflash2"], False),
        ("H2c: mmap + lazy=on + EmptyWorkingSet + DFlash2", ["-lm", "mmap", "-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on", "--moe-cache-mib", "1024", "-md", DFLASH2_PATH, "--spec-type", "draft-dflash2"], True),
        ("H4: dio + moe-cache-mib=1280 + MTP n-max=2", ["-lm", "dio", "-ot", "per_layer_token_embd=CPU", "--moe-cache-mib", "1280", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], False),
    ]
    rows = []
    for name, extra, trim in configs:
        print(f"[AblationV2] Running {name} ...", flush=True)
        r = run_config(name, extra, do_trim=trim)
        print(" ->", r, flush=True)
        rows.append(r)

    lines = [
        "# Empirical Min-RAM & Max-Speed Bounds (`ablation_v2_results.md`)",
        "",
        "| Config | Coding | Decode tok/s | Prefill tok/s | Draft Acc % | VRAM (MiB) | Sys RAM Used | Proc Priv / WS |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        if "error" in r:
            lines.append(f"| {r['name']} | ERR | - | - | - | - | - | {r['error']} |")
        else:
            lines.append(f"| {r['name']} | {'PASS' if r['coding_ok'] else 'FAIL'} | **{r['decode_tps']}** | {r['prefill_tps']} | {r['mtp_acc_pct']}% | {r['vram_mib']} | {r['sys_ram_used_gb']} GB | {r['proc_priv_gb']} / {r['proc_ws_gb']} GB |")
    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\nSaved:", OUT_MD)


if __name__ == "__main__":
    main()
