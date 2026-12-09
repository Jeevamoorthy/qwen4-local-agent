#!/usr/bin/env python3
"""
H6 Experiment: Selective Working-Set Trimming (Threshold + SetProcessWorkingSetSizeEx cap)
Goal: Keep Total System RAM < 17.0 GB while retaining >= 30 tok/s decode speed.
"""
import ctypes, time
import ablation_v2 as a

QUOTA_LIMITS_HARDWS_MAX_ENABLE = 0x00000004
QUOTA_LIMITS_HARDWS_MIN_DISABLE = 0x00000002

def set_ws_cap(pid: int, min_gb: float, max_gb: float) -> bool:
    h = ctypes.windll.kernel32.OpenProcess(a.PROCESS_SET_QUOTA | a.PROCESS_QUERY_INFORMATION, False, pid)
    if not h:
        return False
    try:
        return bool(ctypes.windll.kernel32.SetProcessWorkingSetSizeEx(
            h, ctypes.c_size_t(int(min_gb * 1024**3)), ctypes.c_size_t(int(max_gb * 1024**3)),
            ctypes.c_ulong(QUOTA_LIMITS_HARDWS_MAX_ENABLE | QUOTA_LIMITS_HARDWS_MIN_DISABLE)
        ))
    finally:
        ctypes.windll.kernel32.CloseHandle(h)

def run_h6(name: str, extra_args: list[str], cap_ws_gb: float | None, threshold_ram_gb: float) -> dict:
    pre_vram = a.get_vram_free_mib()
    base_args = [
        a.SERVER_EXE, "-m", a.MODEL_PATH,
        "--host", "127.0.0.1", "--port", str(a.PORT),
        "-np", "1", "--metrics", "-ngl", "99",
        "--n-cpu-moe", "35",
        "-fa", "on", "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
        "--no-context-shift", "--no-reasoning-preserve", "--reasoning-budget", "0",
        "--cache-ram", "128",
        "-c", "65536", "-b", "1024", "-ub", "256", "-t", "8",
    ]
    proc = a.subprocess.Popen(base_args + extra_args, stdout=a.subprocess.DEVNULL, stderr=a.subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 180
        ready = False
        while time.time() < deadline:
            if proc.poll() is not None:
                return {"name": name, "error": f"exited {proc.returncode}"}
            try:
                with a.OPENER.open(f"http://127.0.0.1:{a.PORT}/health", timeout=2) as r:
                    if r.status == 200:
                        ready = True; break
            except Exception:
                pass
            time.sleep(1.5)
        if not ready:
            return {"name": name, "error": "timeout"}

        if cap_ws_gb:
            set_ws_cap(proc.pid, 4.0, cap_ws_gb)

        # Warmup turn
        a.post_chat("Write ONLY a Python function `def merge_intervals(intervals):` that merges overlapping [start, end] pairs and returns them sorted.", max_tokens=256)

        # Selective threshold trim ONLY if SysRAM > threshold_ram_gb
        ram_u, _ = a.get_ram_gb()
        trimmed = False
        if ram_u > threshold_ram_gb:
            a.trim_process_working_set(proc.pid)
            trimmed = True
            time.sleep(0.5)

        # Steady-state 256-tok decode
        g_res = a.post_chat("Explain Mixture-of-Experts routing, KV cache quantization, and speculative decoding in 6 concise numbered technical points.", max_tokens=256)
        timings = g_res.get("timings", {})
        met = a.get_metrics()
        drafts = met.get("spec_decode_num_draft_tokens_total", 0.0)
        acc = met.get("spec_decode_num_accepted_tokens_total", 0.0)
        ram_used, ram_avail = a.get_ram_gb()
        priv_gb, ws_gb = a.get_proc_mem_gib(proc.pid)
        return {
            "name": name, "trimmed": trimmed,
            "decode_tps": round(timings.get("predicted_per_second", 0.0), 2),
            "prefill_tps": round(timings.get("prompt_per_second", 0.0), 2),
            "mtp_acc_pct": round((acc / drafts) * 100.0, 1) if drafts > 0 else 0.0,
            "vram_mib": pre_vram - a.get_vram_free_mib(),
            "sys_ram_used_gb": ram_used, "sys_ram_avail_gb": ram_avail,
            "proc_priv_gb": priv_gb, "proc_ws_gb": ws_gb,
        }
    finally:
        proc.terminate()
        try: proc.wait(timeout=10)
        except Exception: proc.kill()
        time.sleep(2.5)

if __name__ == "__main__":
    for label, args, cap, thr in [
        ("H6a: mmap + lazy=on + WS cap 8.5GB (trim >16.8GB)", ["-lm", "mmap", "-ot", "per_layer_token_embd=CPU", "--lazy-mode", "on", "--moe-cache-mib", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], 8.5, 16.8),
        ("H6b: mmap + lazy=auto + WS cap 8.5GB (trim >16.8GB)", ["-lm", "mmap", "-ot", "per_layer_token_embd=CPU", "--lazy-mode", "auto", "--moe-cache-mib", "1024", "--spec-type", "draft-mtp", "--spec-draft-n-max", "2"], 8.5, 16.8),
    ]:
        print("RUN:", label, flush=True)
        print(" ->", run_h6(label, args, cap, thr), flush=True)
