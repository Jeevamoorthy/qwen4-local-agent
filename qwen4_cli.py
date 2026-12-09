#!/usr/bin/env python3
"""
Terminal Agent CLI for Qwen4-35B-A3B.
- Talks to compacting_proxy.py (127.0.0.1:8081) with persistent session_id
- Single owner of mcp_terminal_server.py (stdio JSON-RPC)
- Idempotent tool-execution ledger + [y/N] confirmation for write/exec tools
- Commands: /new, /compact, /search <q>, /sessions, /stats, /mcp, /exit
"""
import json
import os
import subprocess
import sys
import urllib.request
import uuid

PROXY_URL = os.environ.get("QWEN4_PROXY_URL", "http://127.0.0.1:8080")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MEM_DIR = os.path.join(BASE_DIR, "Qwen4_Workspace", "project_memory")
MCP_SCRIPT = os.path.join(BASE_DIR, "mcp_terminal_server.py")
READ_ONLY_TOOLS = {"list_files", "read_file", "git_status"}


class McpClient:
    def __init__(self):
        self.proc = subprocess.Popen(
            [sys.executable, MCP_SCRIPT],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        self._id = 0
        self.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {}, "clientInfo": {"name": "qwen4-cli", "version": "1.0"}})
        self.tools = self.request("tools/list", {})["tools"]

    def request(self, method: str, params: dict) -> dict:
        self._id += 1
        msg = json.dumps({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params})
        self.proc.stdin.write(msg + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        data = json.loads(line)
        if "error" in data:
            raise RuntimeError(data["error"])
        return data["result"]

    def openai_tools(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}
            }
            for t in self.tools
        ]

    def call(self, name: str, args: dict) -> str:
        res = self.request("tools/call", {"name": name, "arguments": args})
        return "\n".join(c.get("text", "") for c in res.get("content", []))

    def close(self):
        self.proc.terminate()


def post_json(path: str, payload: dict, headers: dict | None = None) -> dict:
    h = {"Content-Type": "application/json"}
    if headers:
        h.update(headers)
    req = urllib.request.Request(f"{PROXY_URL}{path}", data=json.dumps(payload).encode("utf-8"), headers=h)
    with urllib.request.urlopen(req, timeout=300) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_json(path: str) -> dict:
    with urllib.request.urlopen(f"{PROXY_URL}{path}", timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_system_prompt() -> str:
    parts = ["You are Qwen4 local coding assistant. Use tools when helpful. Workspace root is Qwen4_Workspace/workspace."]
    if os.path.isdir(MEM_DIR):
        for fn in sorted(os.listdir(MEM_DIR)):
            if fn.endswith(".md"):
                with open(os.path.join(MEM_DIR, fn), "r", encoding="utf-8") as f:
                    parts.append(f"## {fn}\n{f.read().strip()}")
    return "\n\n".join(parts)


def new_session() -> tuple[str, list[dict]]:
    sid = str(uuid.uuid4())
    return sid, [{"role": "system", "content": load_system_prompt()}]


def main():
    mcp = McpClient()
    oa_tools = mcp.openai_tools()
    session_id, messages = new_session()
    print(f"[qwen4-cli] Ready. Session={session_id[:8]} | MCP tools={[t['name'] for t in mcp.tools]}")
    print("Commands: /new | /compact | /search <query> | /folder [path] | /plugin <git-url> | /plugins | /stats | /mcp | /exit\n")

    try:
        while True:
            user_in = input("you> ").strip()
            if not user_in:
                continue
            if user_in == "/exit":
                break
            if user_in == "/new":
                session_id, messages = new_session()
                print(f"[new conversation] Session={session_id[:8]} (project_memory preserved)")
                continue
            if user_in == "/compact":
                r = post_json("/compact", {"session_id": session_id, "messages": messages, "tools": oa_tools})
                messages = r["messages"]
                print(f"[compact] compacted={r['compacted']} | est_tokens={r['tokens']}")
                continue
            if user_in.startswith("/search "):
                q = urllib.request.quote(user_in[8:].strip())
                r = get_json(f"/search?q={q}")
                for row in r.get("results", []):
                    print(f"  [{row['session_id'][:8]} #{row['rowid']} {row['role']}] {row['snippet']}")
                continue
            if user_in == "/sessions":
                for s in get_json("/sessions").get("sessions", []):
                    print(f"  {s['id'][:8]} | {s['title']}")
                continue
            if user_in == "/stats":
                print(json.dumps(get_json("/health"), indent=2))
                continue
            if user_in == "/folder":
                print("Active folder:", get_json("/api/folder")["active_folder"])
                continue
            if user_in.startswith("/folder "):
                p = user_in[8:].strip().strip('"')
                print("Active folder:", post_json("/api/folder", {"path": p})["active_folder"])
                continue
            if user_in == "/mcp":
                print("MCP Tools:", [t["name"] for t in mcp.tools])
                continue
            if user_in == "/plugins":
                for p in get_json("/api/plugins").get("plugins", []):
                    print(f"  {p['name']} | {p['url']} | {p['detected']}")
                continue
            if user_in.startswith("/plugin "):
                url = user_in[8:].strip()
                ans = input(f"[confirm] Clone & install dependencies for {url}? [y/N]: ").strip().lower()
                if ans == "y":
                    print(json.dumps(post_json("/api/plugins/install", {"url": url, "install_deps": True}), indent=2))
                continue

            messages.append({"role": "user", "content": user_in})
            while True:
                res = post_json("/v1/chat/completions", {
                    "messages": messages,
                    "tools": oa_tools,
                    "temperature": 0.2
                }, headers={"X-Session-Id": session_id})

                pinfo = res.get("_proxy", {})
                if pinfo.get("compacted"):
                    print(f"[auto-compact] Triggered mid-work! Est tokens: {pinfo.get('estimated_prompt_tokens')}")

                msg = res["choices"][0]["message"]
                messages.append(msg)
                tool_calls = msg.get("tool_calls") or []
                if not tool_calls:
                    print(f"\nqwen4> {msg.get('content', '')}\n")
                    break

                for tc in tool_calls:
                    tc_id = tc["id"]
                    tname = tc["function"]["name"]
                    targs = json.loads(tc["function"].get("arguments") or "{}")

                    # Idempotency check in ledger
                    existing = post_json("/ledger/check", {"tool_call_id": tc_id}).get("entry")
                    if existing and existing["state"] == "Succeeded":
                        result_text = existing["result_text"]
                    else:
                        if tname not in READ_ONLY_TOOLS:
                            ans = input(f"[confirm] Run {tname}({targs})? [y/N]: ").strip().lower()
                            if ans != "y":
                                result_text = "User denied tool execution."
                                post_json("/ledger/update", {"tool_call_id": tc_id, "session_id": session_id, "tool_name": tname, "args": targs, "state": "Failed", "result_text": result_text})
                                messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_text})
                                continue
                            targs["approved"] = True

                        post_json("/ledger/update", {"tool_call_id": tc_id, "session_id": session_id, "tool_name": tname, "args": targs, "state": "Running"})
                        result_text = mcp.call(tname, targs)
                        post_json("/ledger/update", {"tool_call_id": tc_id, "session_id": session_id, "tool_name": tname, "args": targs, "state": "Succeeded", "result_text": result_text})

                    print(f"[tool:{tname}] -> {result_text[:180]}{'...' if len(result_text)>180 else ''}")
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": result_text})
    finally:
        mcp.close()


if __name__ == "__main__":
    main()
