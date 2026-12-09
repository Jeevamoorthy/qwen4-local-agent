#!/usr/bin/env python3
"""
Scoped stdio MCP server for Qwen4_Workspace/workspace.
Separates read-only tools (auto) from write/exec tools (require approved=true).
Strips sensitive env vars from child processes.
"""
import json
import os
import subprocess
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ROOT = os.path.abspath(os.path.join(BASE_DIR, "Qwen4_Workspace", "workspace"))
CFG_PATH = os.path.join(BASE_DIR, "Qwen4_Workspace", "workspace_config.json")
os.makedirs(DEFAULT_ROOT, exist_ok=True)


def get_sandbox_root() -> str:
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH, "r", encoding="utf-8") as f:
                p = json.load(f).get("active_folder", "").strip()
            if p and os.path.isdir(p):
                return os.path.abspath(p)
        except Exception:
            pass
    return DEFAULT_ROOT

SENSITIVE_ENV_KEYS = ("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH")

TOOLS = [
    {
        "name": "list_files",
        "description": "Read-only: list files inside the workspace directory.",
        "inputSchema": {"type": "object", "properties": {"subdir": {"type": "string", "default": "."}}}
    },
    {
        "name": "read_file",
        "description": "Read-only: read a UTF-8 text file inside the workspace.",
        "inputSchema": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}
    },
    {
        "name": "git_status",
        "description": "Read-only: show git status/diff/log in the workspace.",
        "inputSchema": {"type": "object", "properties": {"mode": {"type": "string", "enum": ["status", "diff", "log"], "default": "status"}}}
    },
    {
        "name": "write_file",
        "description": "Confirmation-required: write a file inside the workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "content": {"type": "string"}, "approved": {"type": "boolean"}},
            "required": ["path", "content"]
        }
    },
    {
        "name": "run_command",
        "description": "Confirmation-required: run a PowerShell command inside the workspace (no inherited secrets).",
        "inputSchema": {
            "type": "object",
            "properties": {"command": {"type": "string"}, "approved": {"type": "boolean"}},
            "required": ["command"]
        }
    },
    {
        "name": "install_plugin",
        "description": "Confirmation-required: fast one-step GitHub plugin installer (clones repo, installs Python deps or downloads Windows release binary).",
        "inputSchema": {
            "type": "object",
            "properties": {"url": {"type": "string"}, "install_deps": {"type": "boolean", "default": True}, "approved": {"type": "boolean"}},
            "required": ["url"]
        }
    }
]


def safe_path(rel_path: str) -> str:
    root = get_sandbox_root()
    target = os.path.abspath(os.path.join(root, rel_path))
    if not (target == root or target.startswith(root + os.sep)):
        raise ValueError(f"Access denied: path escapes active folder ({rel_path})")
    return target


def sanitized_env() -> dict:
    return {
        k: v for k, v in os.environ.items()
        if not any(s in k.upper() for s in SENSITIVE_ENV_KEYS)
    }


def call_tool(name: str, args: dict) -> str:
    if name == "list_files":
        d = safe_path(args.get("subdir", "."))
        items = sorted(os.listdir(d))[:200]
        return "\n".join(items) if items else "(empty directory)"

    if name == "read_file":
        p = safe_path(args["path"])
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            return f.read(100_000)

    if name == "git_status":
        mode = args.get("mode", "status")
        cmd_map = {"status": ["git", "status", "-s"], "diff": ["git", "diff"], "log": ["git", "log", "-n", "10", "--oneline"]}
        res = subprocess.run(cmd_map.get(mode, ["git", "status", "-s"]), cwd=get_sandbox_root(), env=sanitized_env(), capture_output=True, text=True, timeout=15)
        return (res.stdout + res.stderr).strip() or "(clean)"

    if name == "write_file":
        if not args.get("approved"):
            return "DENIED: write_file requires user confirmation (approved=true)."
        root = get_sandbox_root()
        p = safe_path(args["path"])
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write(args["content"])
        return f"Wrote {len(args['content'])} chars to {os.path.relpath(p, root)}"

    if name == "run_command":
        if not args.get("approved"):
            return "DENIED: run_command requires user confirmation (approved=true)."
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", args["command"]],
            cwd=get_sandbox_root(), env=sanitized_env(), capture_output=True, text=True, timeout=120
        )
        out = f"exit={res.returncode}\n{res.stdout}{res.stderr}"
        return out[:20_000]

    if name == "install_plugin":
        if not args.get("approved"):
            return "DENIED: install_plugin requires user confirmation (approved=true)."
        import plugin_manager
        entry = plugin_manager.install_git_plugin(args["url"], bool(args.get("install_deps", True)))
        return json.dumps(entry, indent=2)

    raise ValueError(f"Unknown tool: {name}")


def main():
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        req_id = req.get("id")
        method = req.get("method", "")
        params = req.get("params", {})

        if method == "initialize":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "qwen4-terminal-mcp", "version": "1.0"}}}
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}
        elif method == "tools/call":
            try:
                text = call_tool(params["name"], params.get("arguments", {}))
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}
            except Exception as e:
                resp = {"jsonrpc": "2.0", "id": req_id, "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]}}
        else:
            resp = {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

        sys.stdout.write(json.dumps(resp) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
