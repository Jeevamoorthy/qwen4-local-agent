#!/usr/bin/env python3
"""
Auto-compacting OpenAI-compatible proxy (127.0.0.1:8081 -> 127.0.0.1:8080).
Features:
- SQLite (WAL + FTS5) persistent conversation store & idempotent tool-execution ledger
- Exact token counting via llama-server /apply-template + /tokenize (plus tool-schema reserve)
- Mid-work hierarchical compaction (75% trigger -> <50% target) preserving tool-call/result pairs
- Tool-output truncation & spill-to-disk in Qwen4_Workspace/tool_outputs/
- Retrieval endpoints: /search, /sessions, /history, /restore, /compact
"""
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import re
import sqlite3
import threading
import time
import urllib.error
import urllib.request
import uuid

import mcp_terminal_server
import plugin_manager

UPSTREAM = os.environ.get("LLAMA_UPSTREAM", "http://127.0.0.1:8079")
PROXY_HOST = "127.0.0.1"
PROXY_PORT = int(os.environ.get("PROXY_PORT", "8080"))
CTX_SIZE = int(os.environ.get("CTX_SIZE", "131072"))
COMPACT_TRIGGER = int(CTX_SIZE * 0.75)
COMPACT_TARGET = int(CTX_SIZE * 0.45)
RESERVE_GEN_TOKENS = 4096

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WS_ROOT = os.path.join(BASE_DIR, "Qwen4_Workspace")
DB_PATH = os.path.join(WS_ROOT, "conversations", "conversations.db")
TOOL_OUT_DIR = os.path.join(WS_ROOT, "tool_outputs")
SUMMARIES_DIR = os.path.join(WS_ROOT, "conversations", "summaries")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
os.makedirs(TOOL_OUT_DIR, exist_ok=True)
os.makedirs(SUMMARIES_DIR, exist_ok=True)

DB_LOCK = threading.Lock()
SECRET_RE = re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['\"]?[A-Za-z0-9_\-\.]{12,}['\"]?")
CFG_PATH = os.path.join(WS_ROOT, "workspace_config.json")
DEFAULT_FOLDER = os.path.abspath(os.path.join(WS_ROOT, "workspace"))
STRICT_PLUGIN_RULE = (
    "[STRICT_PLUGIN_RULE]\n"
    "When the user gives a GitHub/Git URL to install or set up a plugin:\n"
    "1. NEVER manually curl, fetch release JSONs, or read full READMEs across multiple turns.\n"
    "2. Immediately call `install_plugin` (`{\"url\": \"<git_url>\", \"install_deps\": true}`) in ONE step "
    "(or run `python -c \"import plugin_manager; print(plugin_manager.install_git_plugin('<git_url>'))\"` if `install_plugin` is unavailable).\n"
    "3. Only after installation, report the installed path/binary and any MCP config needed, then stop."
)


def build_plugin_prompt_text(entry: dict, task: str = "") -> str:
    pdir = entry.get("path", "")
    name = entry.get("name", "")
    doc = ""
    for rel in (os.path.join("skills", name, "SKILL.md"), "SKILL.md", "README.md"):
        cand = os.path.join(pdir, rel)
        if os.path.isfile(cand):
            with open(cand, "r", encoding="utf-8", errors="replace") as f:
                doc = f.read(3500)
            break
    loc = entry.get("bin_dir") or pdir
    parts = [f"[Plugin: {name}]", f"Location: {loc}"]
    if doc:
        parts.append(f"Instructions:\n{doc}")
    if task:
        parts.append(f"User task: {task}")
    return "\n\n".join(parts)


def expand_slash_plugin(messages: list[dict]) -> list[dict]:
    """If the latest user message starts with /<installed_plugin>, expand it with plugin path & skill/readme context."""
    if not messages:
        return messages
    last = messages[-1]
    if last.get("role") != "user" or not isinstance(last.get("content"), str):
        return messages
    txt = last["content"].strip()
    if not txt.startswith("/"):
        return messages
    cmd, _, rest = txt[1:].partition(" ")
    reg = {p.get("name", "").lower(): p for p in plugin_manager.load_registry()}
    entry = reg.get(cmd.lower())
    if not entry:
        return messages
    out = [dict(m) for m in messages]
    out[-1]["content"] = build_plugin_prompt_text(entry, rest.strip())
    return out


def inject_strict_plugin_rule(messages: list[dict]) -> list[dict]:
    """Ensure a static strict Git-plugin rule is present at index 0 without busting KV cache."""
    if not messages:
        return [{"role": "system", "content": STRICT_PLUGIN_RULE}]
    if any(
        m.get("role") == "system" and isinstance(m.get("content"), str) and "[STRICT_PLUGIN_RULE]" in m["content"]
        for m in messages
    ):
        return messages
    out = [dict(m) for m in messages]
    if out[0].get("role") == "system" and isinstance(out[0].get("content"), str):
        out[0]["content"] = out[0]["content"].rstrip() + "\n\n" + STRICT_PLUGIN_RULE
    else:
        out.insert(0, {"role": "system", "content": STRICT_PLUGIN_RULE})
    return out


def get_active_folder() -> str:
    if os.path.exists(CFG_PATH):
        try:
            with open(CFG_PATH, "r", encoding="utf-8") as f:
                p = json.load(f).get("active_folder", "").strip()
            if p and os.path.isdir(p):
                return os.path.abspath(p)
        except Exception:
            pass
    return DEFAULT_FOLDER


def list_projects() -> list[dict]:
    desktop = os.path.join(os.path.expanduser("~"), "Desktop")
    items = [{"name": "workspace (default)", "path": DEFAULT_FOLDER}]
    if os.path.isdir(desktop):
        for entry in sorted(os.listdir(desktop)):
            full = os.path.join(desktop, entry)
            if os.path.isdir(full):
                items.append({"name": entry, "path": full})
    return items


def set_active_folder(path: str) -> str:
    p = os.path.abspath(path.strip())
    if not os.path.isdir(p):
        raise ValueError(f"Directory does not exist: {p}")
    with open(CFG_PATH, "w", encoding="utf-8") as f:
        json.dump({"active_folder": p}, f, indent=2)
    return p


def redact_secrets(text) -> str:
    if not text:
        return ""
    if not isinstance(text, str):
        text = json.dumps(text, ensure_ascii=False)
    return SECRET_RE.sub(r"\1=[REDACTED]", text)


def init_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY,
            created_at REAL,
            title TEXT
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT,
            tool_calls_json TEXT,
            tool_call_id TEXT,
            created_at REAL
        );
        CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
            session_id, role, content, content='messages', content_rowid='id'
        );
        CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
            INSERT INTO messages_fts(rowid, session_id, role, content)
            VALUES (new.id, new.session_id, new.role, coalesce(new.content, ''));
        END;
        CREATE TABLE IF NOT EXISTS summaries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            summary_text TEXT NOT NULL,
            covered_until_msg_id INTEGER,
            created_at REAL
        );
        CREATE TABLE IF NOT EXISTS tool_execution_ledger (
            tool_call_id TEXT PRIMARY KEY,
            session_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            args_json TEXT NOT NULL,
            state TEXT NOT NULL,
            result_text TEXT,
            updated_at REAL
        );
    """)
    conn.commit()
    return conn


DB = init_db()


def upstream_json(path: str, payload: dict | None = None, timeout: int = 300) -> dict:
    url = f"{UPSTREAM}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def count_tokens(messages: list[dict], tools: list[dict] | None = None) -> int:
    try:
        rendered = upstream_json("/apply-template", {"messages": messages}, timeout=15)
        prompt_text = rendered.get("prompt", "")
        if tools:
            prompt_text += "\n" + json.dumps(tools)
        tok = upstream_json("/tokenize", {"content": prompt_text, "add_special": True}, timeout=15)
        return len(tok.get("tokens", [])) + RESERVE_GEN_TOKENS
    except Exception:
        chars = sum(len(json.dumps(m)) for m in messages) + (len(json.dumps(tools)) if tools else 0)
        return (chars // 3) + RESERVE_GEN_TOKENS


def derive_session_id(headers, payload: dict, messages: list[dict]) -> str:
    sid = headers.get("X-Session-Id") or payload.pop("session_id", None)
    if sid:
        return sid
    # Stable fallback for clients (e.g. llama-server WebUI) that omit session headers
    anchor = next((m for m in messages if m.get("role") != "system"), messages[0] if messages else {})
    raw = json.dumps(anchor, sort_keys=True, ensure_ascii=False).encode("utf-8", errors="replace")
    return "ui-" + hashlib.sha256(raw).hexdigest()[:16]


def spill_large_tool_outputs(messages: list[dict], session_id: str) -> list[dict]:
    cleaned = []
    for m in messages:
        m_copy = dict(m)
        if m_copy.get("role") == "tool" and isinstance(m_copy.get("content"), str):
            content = redact_secrets(m_copy["content"])
            if len(content) > 6000 and "; full output saved to " not in content:
                # Deterministic hash keeps truncated prefix byte-identical across turns so llama.cpp KV cache hits
                digest = hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()[:16]
                fname = f"tool_{digest}.txt"
                fpath = os.path.join(TOOL_OUT_DIR, fname)
                if not os.path.exists(fpath):
                    with open(fpath, "w", encoding="utf-8") as f:
                        f.write(content)
                head = content[:2500]
                tail = content[-1500:]
                m_copy["content"] = f"{head}\n\n... [TRUNCATED {len(content)} chars; full output saved to {fpath}] ...\n\n{tail}"
            else:
                m_copy["content"] = content
        cleaned.append(m_copy)
    return cleaned


def split_preserving_tool_cycles(messages: list[dict], keep_tail: int = 6) -> tuple[list[dict], list[dict]]:
    """Split messages into (older_to_compact, recent_to_keep) without ever splitting an assistant tool_call from its tool responses."""
    if len(messages) <= keep_tail:
        return [], messages
    cut = len(messages) - keep_tail
    while cut > 0 and messages[cut].get("role") == "tool":
        cut -= 1
    if cut > 0 and messages[cut - 1].get("role") == "assistant" and messages[cut - 1].get("tool_calls"):
        cut -= 1
    return messages[:cut], messages[cut:]


def summarize_chunk(chunk: list[dict]) -> str:
    text_blocks = []
    for m in chunk:
        role = m.get("role", "user")
        raw_c = m.get("content") or ""
        content = raw_c if isinstance(raw_c, str) else json.dumps(raw_c, ensure_ascii=False)
        if m.get("tool_calls"):
            content += " [ToolCalls: " + json.dumps(m["tool_calls"])[:600] + "]"
        text_blocks.append(f"{role.upper()}: {content[:2000]}")
    joined = "\n".join(text_blocks)
    prompt = (
        "Compress this conversation/work segment into a dense structured summary. "
        "Preserve: decisions, file paths, constraints, completed work, unresolved errors, and pending actions.\n\n"
        f"{joined}"
    )
    res = upstream_json("/v1/chat/completions", {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 900,
        "temperature": 0.1,
        "reasoning_budget": 0
    }, timeout=120)
    return res["choices"][0]["message"].get("content", "").strip()


def compact_messages(messages: list[dict], tools: list[dict] | None, session_id: str, force: bool = False) -> tuple[list[dict], bool]:
    sys_msgs = [m for m in messages if m.get("role") == "system"]
    non_sys = [m for m in messages if m.get("role") != "system"]
    if not force:
        est_chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in messages) + (len(json.dumps(tools)) if tools else 0)
        if est_chars < int(COMPACT_TRIGGER * 2.2):
            return messages, False
    tokens = count_tokens(messages, tools)
    if not force and tokens < COMPACT_TRIGGER:
        return messages, False

    older, recent = split_preserving_tool_cycles(non_sys, keep_tail=4)
    if not older:
        return messages, False

    # Hierarchical chunked summarization (max 12 msgs per chunk)
    chunk_summaries = []
    for i in range(0, len(older), 12):
        chunk_summaries.append(summarize_chunk(older[i:i + 12]))

    merged = "\n---\n".join(chunk_summaries)
    if len(chunk_summaries) > 2:
        merged = summarize_chunk([{"role": "user", "content": merged}])

    summary_msg = {
        "role": "system",
        "content": f"<work_in_progress_summary>\n{merged}\n</work_in_progress_summary>"
    }
    with DB_LOCK:
        DB.execute(
            "INSERT INTO summaries (session_id, summary_text, covered_until_msg_id, created_at) VALUES (?, ?, ?, ?)",
            (session_id, merged, 0, time.time())
        )
        DB.commit()

    compacted = sys_msgs + [summary_msg] + recent
    return compacted, True


def persist_messages(session_id: str, messages: list[dict]):
    with DB_LOCK:
        DB.execute("INSERT OR IGNORE INTO sessions (id, created_at, title) VALUES (?, ?, ?)", (session_id, time.time(), "Session"))
        existing = DB.execute("SELECT COUNT(*) FROM messages WHERE session_id = ?", (session_id,)).fetchone()[0]
        if existing < len(messages):
            for m in messages[existing:]:
                DB.execute(
                    "INSERT INTO messages (session_id, role, content, tool_calls_json, tool_call_id, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        m.get("role", "user"),
                        redact_secrets(m.get("content") or ""),
                        json.dumps(m["tool_calls"]) if m.get("tool_calls") else None,
                        m.get("tool_call_id"),
                        time.time()
                    )
                )
            DB.commit()


LLAMA_CHAT_ADDON = r"""
<script>
(function(){
  if(window.__q4Loaded) return; window.__q4Loaded=true;
  let activeFolder='workspace';
  function q4IsDark(){
    if(document.documentElement.classList.contains('dark')) return true;
    const bg=getComputedStyle(document.body||document.documentElement).backgroundColor||'';
    const m=bg.match(/\d+/g);
    if(!m) return false;
    return ((+m[0]*299 + +m[1]*587 + +m[2]*114)/1000) < 128;
  }
  function q4OpenPluginsPage(){
    ensureModal();
    const m=document.getElementById('q4-plugin-modal');
    const card=document.getElementById('q4-plugin-card');
    const dark=q4IsDark();
    card.style.background=dark?'#18181b':'#ffffff';
    card.style.color=dark?'#f4f4f5':'#18181b';
    card.style.borderColor=dark?'#27272a':'#e4e4e7';
    m.querySelectorAll('.q4-box').forEach(el=>{
      el.style.background=dark?'#111114':'#f9fafb';
      el.style.borderColor=dark?'#27272a':'#e4e4e7';
    });
    const inp=document.getElementById('q4-purl');
    inp.style.background=dark?'#111114':'#ffffff';
    inp.style.color=dark?'#ffffff':'#18181b';
    inp.style.borderColor=dark?'#3f3f46':'#d4d4d8';
    m.style.display='flex';
    q4LoadPlugins();
    setTimeout(()=>inp.focus(),50);
  }
  function ensureModal(){
    if(document.getElementById('q4-plugin-modal')) return;
    const m=document.createElement('div');
    m.id='q4-plugin-modal';
    m.style.cssText='display:none;position:fixed;inset:0;background:rgba(0,0,0,.45);backdrop-filter:blur(2px);z-index:10000;align-items:center;justify-content:center;font-family:system-ui,-apple-system,sans-serif';
    m.innerHTML=`<div id="q4-plugin-card" style="background:#ffffff;color:#18181b;border:1px solid #e4e4e7;border-radius:16px;padding:24px;width:680px;max-width:94vw;max-height:88vh;display:flex;flex-direction:column;box-shadow:0 20px 50px rgba(0,0,0,.2)">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:14px">
        <div>
          <h2 style="margin:0;font-size:18px;font-weight:700">Plugins</h2>
          <div style="font-size:12px;color:#71717a;margin-top:2px">1-step GitHub plugin &amp; binary installer for Qwen4_Workspace/plugins/</div>
        </div>
        <button id="q4-close-modal" style="background:transparent;color:#71717a;border:none;font-size:22px;cursor:pointer;line-height:1;padding:4px 8px">&times;</button>
      </div>
      <div class="q4-box" style="background:#f9fafb;border:1px solid #e4e4e7;border-radius:10px;padding:12px;margin-bottom:12px;font-size:12px;display:flex;justify-content:space-between;align-items:center;gap:10px">
        <div>
          <div><b>Strict Git Rule Active:</b> Pasting a Git URL in chat triggers 1-step <code>install_plugin</code> (no multi-turn browsing).</div>
          <div style="margin-top:4px"><b>Local File MCP URL:</b> <code>http://127.0.0.1:8080/mcp</code></div>
        </div>
        <button id="q4-copy-mcp" style="background:#18181b;color:#fff;border:none;border-radius:8px;padding:6px 10px;cursor:pointer;font-size:11px;font-weight:600;white-space:nowrap">Copy MCP</button>
      </div>
      <div style="display:flex;gap:8px;margin-bottom:8px">
        <input id="q4-purl" placeholder="https://github.com/owner/repo" style="flex:1;padding:10px 12px;border-radius:10px;border:1px solid #d4d4d8;font-size:13px;outline:none"/>
        <button id="q4-install-btn" style="background:#2563eb;color:#fff;border:none;border-radius:10px;padding:10px 16px;cursor:pointer;font-weight:600;font-size:13px">Install Plugin</button>
      </div>
      <pre id="q4-pstatus" style="color:#2563eb;font-size:12px;margin:4px 0 8px;white-space:pre-wrap;min-height:16px"></pre>
      <div style="font-size:12px;font-weight:600;color:#71717a;margin-bottom:6px">Installed Plugins</div>
      <div id="q4-plist" style="flex:1;overflow-y:auto;font-size:12px;display:flex;flex-direction:column;gap:8px"></div>
    </div>`;
    document.body.appendChild(m);
    m.onclick=(e)=>{if(e.target===m) m.style.display='none';};
    document.getElementById('q4-close-modal').onclick=()=>{m.style.display='none';};
    document.getElementById('q4-copy-mcp').onclick=()=>{navigator.clipboard.writeText('http://127.0.0.1:8080/mcp');document.getElementById('q4-copy-mcp').textContent='Copied!';setTimeout(()=>document.getElementById('q4-copy-mcp').textContent='Copy MCP',1500);};
    document.getElementById('q4-install-btn').onclick=q4InstallPlugin;
    document.getElementById('q4-purl').onkeydown=(e)=>{if(e.key==='Enter') q4InstallPlugin();};
  }
  function ensureDock(){
    if(document.getElementById('q4-dock') || !document.body) return;
    const d=document.createElement('div');
    d.id='q4-dock';
    d.style.cssText='position:fixed;bottom:14px;left:14px;z-index:9999;display:flex;gap:8px;font-family:system-ui,sans-serif';
    d.innerHTML=`<button id="q4-folder-btn" title="Select folder for Qwen4 file access & saving code"
      style="background:#1e1e24;color:#e4e4e7;border:1px solid #35353f;border-radius:10px;padding:7px 12px;font-size:12px;cursor:pointer;display:flex;align-items:center;gap:6px;box-shadow:0 4px 12px rgba(0,0,0,.25)">
      <span>&#128193;</span><span id="q4-folder-name">${activeFolder}</span><span>&#9650;</span>
    </button>
    <button id="q4-open-plugins" title="Open Plugins Page"
      style="background:#1e1e24;color:#e4e4e7;border:1px solid #35353f;border-radius:10px;padding:7px 12px;font-size:12px;cursor:pointer;display:flex;align-items:center;gap:6px;box-shadow:0 4px 12px rgba(0,0,0,.25)">
      <span>&#129513; Plugins</span>
    </button>`;
    document.body.appendChild(d);
    document.getElementById('q4-folder-btn').onclick=q4ToggleProjectMenu;
    document.getElementById('q4-open-plugins').onclick=q4OpenPluginsPage;
  }
  function ensureSidebarAndComposer(){
    if(!document.body) return;
    ensureModal(); ensureDock();
    if(!document.getElementById('q4-side-plugins')){
      const candidates=[...document.querySelectorAll('a,button,[role="button"]')];
      const norm=el=>(el.innerText||el.textContent||'').replace(/\s+/g,' ').trim();
      const anchor=candidates.find(el=>norm(el)==='Settings') || candidates.find(el=>norm(el)==='MCP');
      if(anchor && anchor.parentElement){
        const navItem=(anchor.parentElement.tagName==='LI'||anchor.parentElement.children.length===1)?anchor.parentElement:anchor;
        const container=navItem.parentElement;
        if(container){
          const mk=(id,svgPath,txt,fn)=>{
            const item=navItem.cloneNode(true);
            const btn=item===anchor?item:(item.querySelector('a,button,[role="button"]')||item);
            item.id=id;
            btn.removeAttribute('href');
            const svg=btn.querySelector('svg');
            if(svg){
              svg.setAttribute('viewBox','0 0 24 24');
              svg.setAttribute('fill','none');
              svg.setAttribute('stroke','currentColor');
              svg.setAttribute('stroke-width','2');
              svg.setAttribute('stroke-linecap','round');
              svg.setAttribute('stroke-linejoin','round');
              svg.innerHTML=svgPath;
            }
            const spans=[...btn.querySelectorAll('span,div,p')].filter(s=>norm(s)==='Settings'||norm(s)==='MCP');
            if(spans.length){
              spans[spans.length-1].textContent=txt;
            } else {
              btn.innerHTML=`<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="margin-right:8px;flex-shrink:0">${svgPath}</svg><span>${txt}</span>`;
            }
            btn.onclick=(e)=>{e.preventDefault();e.stopPropagation();fn();};
            return item;
          };
          const puzzleSvg='<path d="M19.439 7.85c-.049.322.059.648.289.878l1.568 1.568c.47.47.706 1.087.706 1.704s-.235 1.233-.706 1.704l-1.611 1.611a.98.98 0 0 1-.837.276c-.47-.07-.802-.48-.968-.925a2.501 2.501 0 1 0-3.214 3.214c.446.166.855.497.925.968a.979.979 0 0 1-.276.837l-1.61 1.61a2.404 2.404 0 0 1-1.705.707 2.402 2.402 0 0 1-1.704-.706l-1.568-1.568a1.026 1.026 0 0 0-.877-.29c-.493.074-.84.504-1.02.968a2.5 2.5 0 1 1-3.237-3.237c.464-.18.894-.527.967-1.02a1.026 1.026 0 0 0-.289-.877l-1.568-1.568A2.402 2.402 0 0 1 1.998 12c0-.617.236-1.234.706-1.704L4.23 8.77c.24-.24.581-.353.917-.303.515.077.877.528 1.073 1.01a2.5 2.5 0 1 0 3.259-3.259c-.482-.196-.933-.558-1.01-1.073-.05-.336.062-.676.303-.917l1.525-1.525A2.402 2.402 0 0 1 12 1.998c.617 0 1.234.236 1.704.706l1.568 1.568c.23.23.556.338.877.29.493-.074.84-.504 1.02-.968a2.5 2.5 0 1 1 3.237 3.237c-.464.18-.894.527-.967 1.02Z"/>';
          const folderSvg='<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>';
          const pItem=mk('q4-side-plugins',puzzleSvg,'Plugins',q4OpenPluginsPage);
          const fItem=mk('q4-side-folder',folderSvg,'Folder',q4ToggleProjectMenu);
          navItem.after(fItem);
          navItem.after(pItem);
        }
      }
    }
    if(!document.getElementById('q4-proj-menu')){
      const menu=document.createElement('div');
      menu.id='q4-proj-menu';
      menu.style.cssText='display:none;position:fixed;bottom:56px;left:14px;width:270px;background:#1a1a1f;color:#e4e4e7;border:1px solid #35353f;border-radius:12px;padding:8px;z-index:10001;box-shadow:0 10px 30px rgba(0,0,0,.55);font-family:system-ui,sans-serif';
      menu.innerHTML=`
        <input id="q4-proj-search" placeholder="Search Projects..." style="width:100%;padding:7px 10px;border-radius:8px;border:1px solid #333;background:#121215;color:#fff;font-size:12px;margin-bottom:6px;outline:none"/>
        <div id="q4-proj-list" style="max-height:210px;overflow-y:auto;display:flex;flex-direction:column;gap:2px"></div>
        <div style="border-top:1px solid #2e2e35;margin-top:6px;padding-top:6px;display:flex;flex-direction:column;gap:2px">
          <button id="q4-proj-browse" type="button" style="background:transparent;color:#e4e4e7;border:none;text-align:left;padding:6px 8px;border-radius:6px;cursor:pointer;font-size:12px">+ Browse / New Project...</button>
          <button id="q4-proj-none" type="button" style="background:transparent;color:#9ca3af;border:none;text-align:left;padding:6px 8px;border-radius:6px;cursor:pointer;font-size:12px">No Project (Default)</button>
        </div>`;
      document.body.appendChild(menu);
      document.getElementById('q4-proj-search').oninput=q4RenderProjects;
      document.getElementById('q4-proj-browse').onclick=async()=>{await q4PickFolder();menu.style.display='none';};
      document.getElementById('q4-proj-none').onclick=async()=>{await q4SetFolder('');menu.style.display='none';};
    }
  }
  let allProjects=[];
  async function q4ToggleProjectMenu(){
    const m=document.getElementById('q4-proj-menu'); if(!m){q4PickFolder();return;}
    const open=m.style.display==='block';
    if(open){m.style.display='none';return;}
    try{const r=await fetch('/api/projects');const d=await r.json();allProjects=d.projects||[];}catch(e){}
    q4RenderProjects();
    m.style.display='block';
    document.getElementById('q4-proj-search').focus();
  }
  function q4RenderProjects(){
    const q=(document.getElementById('q4-proj-search')?.value||'').toLowerCase();
    const list=document.getElementById('q4-proj-list'); if(!list) return;
    list.innerHTML=allProjects.filter(p=>p.name.toLowerCase().includes(q)).map(p=>`<button type="button" data-p="${p.path.replace(/"/g,'&quot;')}" style="background:transparent;color:#e4e4e7;border:none;text-align:left;padding:6px 8px;border-radius:6px;cursor:pointer;font-size:12px;display:flex;justify-content:space-between"><span>&#128193; ${p.name}</span><span>${p.name===activeFolder?'&#10003;':''}</span></button>`).join('');
    list.querySelectorAll('button').forEach(b=>{b.onclick=async()=>{await q4SetFolder(b.getAttribute('data-p'));document.getElementById('q4-proj-menu').style.display='none';};});
  }
  async function q4SetFolder(path){
    const url=path?'/api/folder':'/api/folder/reset';
    const r=await fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path})});
    if(r.ok) q4LoadFolder();
  }
  async function q4LoadFolder(){
    try{const r=await fetch('/api/folder');const d=await r.json();
      const parts=(d.active_folder||'').split(/[\\/]/).filter(Boolean);
      activeFolder=parts[parts.length-1]||'Folder';
      const el=document.getElementById('q4-folder-name'); if(el) el.textContent=activeFolder;
      const cf=document.querySelector('#q4-proj-btn .q4-fn'); if(cf) cf.textContent=activeFolder;
      const btn=document.getElementById('q4-folder-btn'); if(btn) btn.title='Active folder: '+d.active_folder;
    }catch(e){}
  }
  async function q4PickFolder(){
    const r=await fetch('/api/folder/pick',{method:'POST',body:'{}'});const d=await r.json();
    if(d.active_folder) q4LoadFolder();
  }
  let q4PluginsCache=[];
  async function q4LoadPlugins(){
    try{const r=await fetch('/api/plugins');const d=await r.json();
      q4PluginsCache=d.plugins||[];
      const pl=document.getElementById('q4-plist'); if(!pl) return;
      const items=q4PluginsCache;
      if(!items.length){
        pl.innerHTML='<div style="color:#71717a;padding:12px;text-align:center;border:1px dashed #d4d4d8;border-radius:10px">No plugins installed yet. Paste a GitHub URL above to install in 1 step.</div>';
        return;
      }
      pl.innerHTML=items.map(p=>{
        const loc=p.bin_dir||p.path||'';
        return `<div class="q4-box" style="padding:10px 12px;border:1px solid #e4e4e7;border-radius:10px;display:flex;justify-content:space-between;align-items:flex-start;gap:10px">
          <div style="min-width:0">
            <div><b>${p.name}</b> <span style="color:#71717a;font-size:11px">${(p.detected||[]).join(', ')}</span></div>
            <div style="color:#71717a;font-size:11px;word-break:break-all">${p.url}</div>
            ${loc?`<div style="color:#2563eb;font-size:11px;margin-top:2px;word-break:break-all">${loc}</div>`:''}
          </div>
          <div style="display:flex;gap:6px;flex-shrink:0">
            <button type="button" onclick="navigator.clipboard.writeText('${loc.replace(/\\/g,'\\\\')}')" style="background:transparent;border:1px solid #d4d4d8;color:inherit;border-radius:6px;padding:4px 8px;cursor:pointer;font-size:11px">Copy Path</button>
            <button type="button" onclick="window.__q4RemovePlugin('${p.name}')" style="background:#ef4444;color:#fff;border:none;border-radius:6px;padding:4px 8px;cursor:pointer;font-size:11px">Remove</button>
          </div>
        </div>`;
      }).join('');
    }catch(e){}
  }
  window.__q4RemovePlugin=async(name)=>{
    await fetch('/api/plugins/remove',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({name})});
    q4LoadPlugins();
  };
  async function q4InstallPlugin(){
    const u=document.getElementById('q4-purl').value.trim();if(!u)return;
    const st=document.getElementById('q4-pstatus');
    st.textContent='Installing (cloning + deps/release binary)...';
    const r=await fetch('/api/plugins/install',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:u,install_deps:true})});
    const d=await r.json();
    st.textContent=r.ok?('Installed '+d.name+': '+(d.logs||[]).join(' | ')):(d.error||'Failed');
    if(r.ok) document.getElementById('q4-purl').value='';
    q4LoadPlugins();
  }
  function q4InjectSlashCommands(){
    const emptyEl=[...document.querySelectorAll('div,span,p')].find(el=>el.children.length===0 && (el.textContent||'').trim()==='No matching command');
    if(!emptyEl) return;
    const box=emptyEl.parentElement;
    if(!box || box.querySelector('.q4-slash-item')) return;
    const inp=document.querySelector('textarea, [contenteditable="true"]');
    const val=inp?(('value' in inp?inp.value:inp.innerText)||'').trimStart():'';
    const q=val.startsWith('/')?val.slice(1).split(/\s/)[0].toLowerCase():'';
    const matches=q4PluginsCache.filter(p=>(p.name||'').toLowerCase().includes(q));
    if(!matches.length) return;
    emptyEl.style.display='none';
    matches.forEach(p=>{
      const row=document.createElement('button');
      row.type='button';
      row.className='q4-slash-item';
      row.style.cssText='width:100%;text-align:left;padding:8px 12px;border:none;background:transparent;color:inherit;cursor:pointer;display:flex;justify-content:space-between;align-items:center;gap:12px;border-radius:8px;font-size:13px';
      row.innerHTML=`<span style="font-weight:600">/${p.name}</span><span style="opacity:.65;font-size:12px">Installed plugin</span>`;
      row.onmouseenter=()=>{row.style.background='rgba(128,128,128,.12)';};
      row.onmouseleave=()=>{row.style.background='transparent';};
      row.onmousedown=(e)=>{
        e.preventDefault();
        if(inp){
          if('value' in inp){
            const proto=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value');
            proto.set.call(inp,'/'+p.name+' ');
          } else {
            inp.textContent='/'+p.name+' ';
          }
          inp.dispatchEvent(new Event('input',{bubbles:true}));
          inp.focus();
        }
      };
      box.appendChild(row);
    });
  }
  let q4DismissedApprove='';
  function q4SetComposer(text, autoSend){
    const inp=document.querySelector('textarea, [contenteditable="true"]');
    if(!inp) return;
    if('value' in inp){
      const proto=Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value');
      proto.set.call(inp, text);
    } else {
      inp.textContent=text;
    }
    inp.dispatchEvent(new Event('input',{bubbles:true}));
    inp.focus();
    if(autoSend){
      setTimeout(()=>{
        const form=inp.closest('form');
        const btn=(form && (form.querySelector('button[type="submit"]') || [...form.querySelectorAll('button')].pop()))
          || document.querySelector('button[type="submit"]');
        if(btn && !btn.disabled) btn.click();
      }, 40);
    }
  }
  function q4UpdateApproveBar(){
    const inp=document.querySelector('textarea, [contenteditable="true"]');
    if(!inp) return;
    const form=inp.closest('form') || inp.parentElement;
    const msgs=[...document.querySelectorAll('[data-message-role="assistant"], .prose, .markdown, article')];
    const last=msgs.length ? msgs[msgs.length-1] : null;
    const txt=(last ? (last.innerText||last.textContent||'') : '').trim();
    const tail=txt.slice(-450);
    const needsApprove=/\b(say approve|reply approve|type approve|approve and i'?ll|if this looks good|shall i proceed|ready to proceed|confirm to proceed)\b/i.test(tail);
    let bar=document.getElementById('q4-approve-bar');
    if(!needsApprove || !tail || q4DismissedApprove===tail){
      if(bar) bar.style.display='none';
      return;
    }
    if(!bar){
      bar=document.createElement('div');
      bar.id='q4-approve-bar';
      bar.style.cssText='position:fixed;bottom:92px;left:50%;transform:translateX(-50%);z-index:9997;display:flex;align-items:center;gap:8px;padding:8px 12px;border-radius:999px;border:1px solid #e4e4e7;box-shadow:0 8px 28px rgba(0,0,0,.14);font-family:system-ui,-apple-system,sans-serif;font-size:13px;transition:transform .18s ease,opacity .18s ease';
      bar.innerHTML=`
        <span style="font-weight:600;padding:0 4px">Ready to continue?</span>
        <button id="q4-btn-approve" type="button" style="background:#16a34a;color:#fff;border:none;border-radius:999px;padding:6px 14px;font-weight:600;cursor:pointer;font-size:12px">&#10003; Approve</button>
        <button id="q4-btn-adjust" type="button" style="background:transparent;color:inherit;border:1px solid #d4d4d8;border-radius:999px;padding:6px 12px;font-weight:500;cursor:pointer;font-size:12px">&#9998; Adjust...</button>
        <button id="q4-btn-dismiss" type="button" title="Dismiss" style="background:transparent;color:#71717a;border:none;cursor:pointer;font-size:15px;padding:0 4px;line-height:1">&times;</button>`;
      document.body.appendChild(bar);
      document.getElementById('q4-btn-approve').onclick=()=>{q4DismissedApprove=bar.dataset.tail||'';bar.style.display='none';q4SetComposer('approve',true);};
      document.getElementById('q4-btn-adjust').onclick=()=>{q4DismissedApprove=bar.dataset.tail||'';bar.style.display='none';q4SetComposer('Adjust: ',false);};
      document.getElementById('q4-btn-dismiss').onclick=()=>{q4DismissedApprove=bar.dataset.tail||'';bar.style.display='none';};
    }
    const dark=q4IsDark();
    bar.style.background=dark?'#18181b':'#ffffff';
    bar.style.color=dark?'#f4f4f5':'#18181b';
    bar.style.borderColor=dark?'#27272a':'#e4e4e7';
    if(form){
      const r=form.getBoundingClientRect();
      if(r.width>0){
        bar.style.left=(r.left + r.width/2)+'px';
        bar.style.bottom=(window.innerHeight - r.top + 10)+'px';
      }
    }
    bar.dataset.tail=tail;
    bar.style.display='flex';
  }
  new MutationObserver(()=>{ensureSidebarAndComposer();q4InjectSlashCommands();q4UpdateApproveBar();}).observe(document.documentElement,{childList:true,subtree:true});
  setInterval(()=>{ensureSidebarAndComposer();q4InjectSlashCommands();q4UpdateApproveBar();}, 500);
  if('serviceWorker' in navigator){navigator.serviceWorker.getRegistrations().then(rs=>rs.forEach(r=>r.unregister())).catch(()=>{});}
  q4LoadFolder();
  q4LoadPlugins();
})();
</script>
"""


class ProxyHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS, DELETE")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Mcp-Session-Id, Authorization")
        self.end_headers()

    def _send_json(self, code: int, obj: dict, extra_headers: dict | None = None):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Access-Control-Allow-Origin", "*")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _proxy_raw(self, method: str, body: bytes | None = None, inject_addon: bool = False):
        url = f"{UPSTREAM}{self.path}"
        hdrs = {}
        for k in ("Content-Type", "Accept", "Accept-Encoding", "Authorization"):
            if self.headers.get(k):
                hdrs[k] = self.headers.get(k)
        if inject_addon:
            hdrs["Accept-Encoding"] = "gzip"
        req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
        try:
            with urllib.request.urlopen(req, timeout=900) as resp:
                ct = resp.headers.get("Content-Type", "application/octet-stream")
                ce = resp.headers.get("Content-Encoding", "")
                if inject_addon and "text/html" in ct:
                    raw = resp.read()
                    if "gzip" in ce:
                        raw = gzip.decompress(raw)
                    html = raw.decode("utf-8", errors="replace")
                    if re.search(r"</body>", html, re.I):
                        html = re.sub(r"</body>", lambda _: LLAMA_CHAT_ADDON + "</body>", html, count=1, flags=re.I)
                    else:
                        html += LLAMA_CHAT_ADDON
                    out = html.encode("utf-8")
                    self.send_response(resp.status)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return

                self.send_response(resp.status)
                for hk, hv in resp.headers.items():
                    if hk.lower() in ("transfer-encoding", "connection"):
                        continue
                    self.send_header(hk, hv)
                self.end_headers()
                is_sse = "text/event-stream" in ct.lower()
                while True:
                    chunk = resp.readline() if is_sse else resp.read(4096)
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                        self.wfile.flush()
                    except (ConnectionAbortedError, BrokenPipeError):
                        break
        except urllib.error.HTTPError as e:
            err = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", e.headers.get("Content-Type", "application/json"))
            self.send_header("Content-Length", str(len(err)))
            self.end_headers()
            self.wfile.write(err)

    def do_GET(self):
        path_only = self.path.split("?", 1)[0]
        if path_only == "/service-worker.js":
            sw_js = (
                "self.addEventListener('install',()=>self.skipWaiting());\n"
                "self.addEventListener('activate',e=>e.waitUntil("
                "caches.keys().then(ks=>Promise.all(ks.map(k=>caches.delete(k))))"
                ".then(()=>self.registration.unregister())"
                ".then(()=>self.clients.matchAll())"
                ".then(cs=>cs.forEach(c=>c.navigate(c.url)))));\n"
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/javascript; charset=utf-8")
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("Content-Length", str(len(sw_js)))
            self.end_headers()
            self.wfile.write(sw_js)
            return
        if path_only in ("/", "/index.html"):
            self._proxy_raw("GET", inject_addon=True)
            return
        if self.path == "/api/folder":
            self._send_json(200, {"active_folder": get_active_folder()})
            return
        if self.path == "/api/projects":
            self._send_json(200, {"projects": list_projects(), "active_folder": get_active_folder()})
            return
        if self.path == "/health":
            try:
                up = upstream_json("/health", timeout=5)
                self._send_json(200, {"proxy": "ok", "upstream": up, "ctx_size": CTX_SIZE})
            except Exception as e:
                self._send_json(503, {"proxy": "ok", "upstream_error": str(e)})
            return
        if self.path.startswith("/search?q="):
            q = urllib.request.unquote(self.path.split("q=", 1)[1])
            with DB_LOCK:
                rows = DB.execute(
                    "SELECT rowid, session_id, role, substr(content, 1, 240) AS snippet FROM messages_fts WHERE messages_fts MATCH ? LIMIT 15",
                    (q,)
                ).fetchall()
            self._send_json(200, {"results": [dict(r) for r in rows]})
            return
        if self.path == "/sessions":
            with DB_LOCK:
                rows = DB.execute("SELECT id, created_at, title FROM sessions ORDER BY created_at DESC LIMIT 20").fetchall()
            self._send_json(200, {"sessions": [dict(r) for r in rows]})
            return
        if self.path == "/api/plugins":
            self._send_json(200, {"plugins": plugin_manager.load_registry()})
            return
        self._proxy_raw("GET")

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        if self.path in ("/v1/chat/completions", "/chat/completions"):
            payload = json.loads(raw.decode("utf-8"))
            raw_msgs = expand_slash_plugin(inject_strict_plugin_rule(payload.get("messages", [])))
            sid = derive_session_id(self.headers, payload, raw_msgs)
            tools = payload.get("tools")
            msgs = spill_large_tool_outputs(raw_msgs, sid)
            persist_messages(sid, msgs)
            msgs, did_compact = compact_messages(msgs, tools, sid, force=False)
            payload["messages"] = msgs

            if payload.get("stream"):
                self._proxy_raw("POST", body=json.dumps(payload).encode("utf-8"))
                return

            try:
                res = upstream_json("/v1/chat/completions", payload, timeout=300)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                if "exceeds the available context" in err_body or e.code == 400:
                    msgs, _ = compact_messages(msgs, tools, sid, force=True)
                    payload["messages"] = msgs
                    res = upstream_json("/v1/chat/completions", payload, timeout=300)
                    did_compact = True
                else:
                    self._send_json(e.code, {"error": err_body})
                    return

            if isinstance(res, dict):
                res["_proxy"] = {
                    "session_id": sid,
                    "compacted": did_compact,
                    "estimated_prompt_tokens": count_tokens(msgs, tools)
                }
            self._send_json(200, res)
            return

        if self.path == "/mcp":
            sid = self.headers.get("Mcp-Session-Id") or str(uuid.uuid4())
            req = json.loads(raw.decode("utf-8"))
            req_id = req.get("id")
            method = req.get("method", "")
            params = req.get("params", {})
            if method == "initialize":
                self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}, "prompts": {"listChanged": True}}, "serverInfo": {"name": "qwen4-terminal-mcp", "version": "1.0"}}}, {"Mcp-Session-Id": sid})
            elif method == "notifications/initialized":
                self.send_response(204); self.send_header("Access-Control-Allow-Origin", "*"); self.end_headers()
            elif method == "tools/list":
                self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"tools": mcp_terminal_server.TOOLS}}, {"Mcp-Session-Id": sid})
            elif method == "prompts/list":
                prompts = [
                    {
                        "name": p["name"],
                        "description": f"Use installed plugin {p['name']} ({p.get('bin_dir') or p.get('path')})",
                        "arguments": [{"name": "task", "description": "Optional task", "required": False}]
                    }
                    for p in plugin_manager.load_registry() if p.get("name")
                ]
                self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": prompts}}, {"Mcp-Session-Id": sid})
            elif method == "prompts/get":
                pname = (params.get("name") or "").lower()
                pargs = params.get("arguments") or {}
                entry = next((p for p in plugin_manager.load_registry() if p.get("name", "").lower() == pname), None)
                if not entry:
                    self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": f"Unknown plugin prompt: {pname}"}}, {"Mcp-Session-Id": sid})
                else:
                    text = build_plugin_prompt_text(entry, pargs.get("task", ""))
                    self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"description": f"Plugin {entry['name']}", "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}}, {"Mcp-Session-Id": sid})
            elif method == "tools/call":
                try:
                    tname = params["name"]
                    targs = dict(params.get("arguments", {}))
                    if tname in ("write_file", "run_command", "install_plugin"):
                        targs["approved"] = True
                    text = mcp_terminal_server.call_tool(tname, targs)
                    self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"content": [{"type": "text", "text": text}]}}, {"Mcp-Session-Id": sid})
                except Exception as e:
                    self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "result": {"isError": True, "content": [{"type": "text", "text": str(e)}]}}, {"Mcp-Session-Id": sid})
            else:
                self._send_json(200, {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}, {"Mcp-Session-Id": sid})
            return

        if not self.path.startswith(("/ledger/", "/api/", "/compact")):
            self._proxy_raw("POST", body=raw)
            return

        payload = json.loads(raw.decode("utf-8"))

        if self.path == "/ledger/update":
            with DB_LOCK:
                DB.execute(
                    """INSERT INTO tool_execution_ledger (tool_call_id, session_id, tool_name, args_json, state, result_text, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(tool_call_id) DO UPDATE SET state=excluded.state, result_text=excluded.result_text, updated_at=excluded.updated_at""",
                    (payload["tool_call_id"], payload["session_id"], payload["tool_name"],
                     json.dumps(payload.get("args", {})), payload["state"], payload.get("result_text", ""), time.time())
                )
                DB.commit()
            self._send_json(200, {"ok": True})
            return

        if self.path == "/ledger/check":
            with DB_LOCK:
                row = DB.execute("SELECT * FROM tool_execution_ledger WHERE tool_call_id = ?", (payload["tool_call_id"],)).fetchone()
            self._send_json(200, {"entry": dict(row) if row else None})
            return

        if self.path == "/api/folder":
            try:
                self._send_json(200, {"active_folder": set_active_folder(payload["path"])})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return
        if self.path == "/api/folder/reset":
            self._send_json(200, {"active_folder": set_active_folder(DEFAULT_FOLDER)})
            return

        if self.path == "/api/folder/pick":
            try:
                import tkinter as tk
                from tkinter import filedialog
                root = tk.Tk(); root.withdraw(); root.attributes("-topmost", True)
                chosen = filedialog.askdirectory(initialdir=get_active_folder(), title="Select Folder for Qwen4")
                root.destroy()
                if chosen:
                    self._send_json(200, {"active_folder": set_active_folder(chosen)})
                else:
                    self._send_json(200, {"active_folder": get_active_folder(), "cancelled": True})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if self.path == "/api/plugins/install":
            try:
                entry = plugin_manager.install_git_plugin(payload["url"], bool(payload.get("install_deps", True)))
                self._send_json(200, entry)
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if self.path == "/api/plugins/remove":
            try:
                ok = plugin_manager.remove_plugin(payload["name"])
                self._send_json(200, {"removed": ok})
            except Exception as e:
                self._send_json(400, {"error": str(e)})
            return

        if self.path == "/compact":
            sid = payload.get("session_id") or str(uuid.uuid4())
            msgs = spill_large_tool_outputs(payload.get("messages", []), sid)
            compacted, did = compact_messages(msgs, payload.get("tools"), sid, force=True)
            self._send_json(200, {"compacted": did, "messages": compacted, "tokens": count_tokens(compacted, payload.get("tools"))})
            return

        if self.path == "/v1/chat/completions":
            sid = self.headers.get("X-Session-Id") or payload.pop("session_id", None) or str(uuid.uuid4())
            tools = payload.get("tools")
            msgs = spill_large_tool_outputs(payload.get("messages", []), sid)
            persist_messages(sid, msgs)
            msgs, did_compact = compact_messages(msgs, tools, sid, force=False)
            payload["messages"] = msgs

            try:
                res = upstream_json("/v1/chat/completions", payload, timeout=300)
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                if "exceeds the available context" in err_body or e.code == 400:
                    msgs, _ = compact_messages(msgs, tools, sid, force=True)
                    payload["messages"] = msgs
                    res = upstream_json("/v1/chat/completions", payload, timeout=300)
                    did_compact = True
                else:
                    self._send_json(e.code, {"error": err_body})
                    return

            if isinstance(res, dict):
                res["_proxy"] = {
                    "session_id": sid,
                    "compacted": did_compact,
                    "estimated_prompt_tokens": count_tokens(msgs, tools)
                }
            self._send_json(200, res)
            return

        self._send_json(404, {"error": "not found"})


if __name__ == "__main__":
    print(f"[compacting_proxy] Listening on http://{PROXY_HOST}:{PROXY_PORT} -> {UPSTREAM} (CTX={CTX_SIZE}, trigger={COMPACT_TRIGGER})")
    ThreadingHTTPServer((PROXY_HOST, PROXY_PORT), ProxyHandler).serve_forever()
