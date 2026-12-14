//! QEE v1 — Rust Execution Control Layer & MCP Multiplexer between Qwen4 and MCP servers.
use crate::tools::{self, ws};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    process::Stdio,
    sync::{atomic::{AtomicU64, Ordering}, Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    process::{Child, ChildStdin, ChildStdout, Command},
    sync::Mutex as AsyncMutex,
    time::{timeout, Duration},
};

const READ_ONLY: &[&str] = &[
    "read_file", "list_files", "git_status",
    "find_symbol", "find_referencing_symbols", "get_symbols_overview", "search_for_pattern",
    "query_graph", "get_node", "get_neighbors", "get_section", "get_community", "affected",
    "ctx_search", "ctx_stats",
];
const EDIT_TOOLS: &[&str] = &[
    "write_file", "replace_symbol_body", "insert_after_symbol", "insert_before_symbol", "rename_symbol",
];
const EXEC_TOOLS: &[&str] = &["run_command", "ctx_execute", "ctx_batch"];
const SYMBOL_TOOLS: &[&str] = &["find_symbol", "find_referencing_symbols", "get_symbols_overview"];

fn now() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64() }
fn sha16(s: &[u8]) -> String { Sha256::digest(s).iter().take(8).map(|b| format!("{b:02x}")).collect() }

fn extract_target(args: &Value) -> String {
    for k in ["path", "relative_path", "file_path", "file", "subdir", "name_path_pattern"] {
        if let Some(v) = args[k].as_str().map(str::trim).filter(|v| !v.is_empty()) {
            return v.replace('\\', "/");
        }
    }
    String::new()
}

fn classify_op(name: &str) -> &'static str {
    if EDIT_TOOLS.contains(&name) { "edit" }
    else if EXEC_TOOLS.contains(&name) { "exec" }
    else if SYMBOL_TOOLS.contains(&name) { "symbol" }
    else if READ_ONLY.contains(&name) { "read" }
    else { "other" }
}

fn is_error_result(res: &Value) -> (bool, String) {
    if let Some(e) = res.get("error") { return (true, e.to_string()); }
    let r = &res["result"];
    let txt: String = r["content"].as_array().into_iter().flatten()
        .filter_map(|c| c["text"].as_str()).collect::<Vec<_>>().join("");
    if r["isError"] == true {
        return (true, if txt.is_empty() { "Tool returned isError=true".into() } else { txt });
    }
    let low = txt.to_lowercase();
    if (low.contains("exit=") && !low.contains("exit=0")) || (low.contains("exit code: ") && !low.contains("exit code: 0")) {
        return (true, txt.chars().take(500).collect());
    }
    (false, String::new())
}

fn target_state_hash(root: &Path, target: &str) -> String {
    if !target.is_empty() {
        let p = Path::new(target);
        let full = if p.is_absolute() { p.to_path_buf() } else { root.join(target) };
        if let Ok(bytes) = std::fs::read(&full) { return sha16(&bytes); }
    }
    let mut items: Vec<String> = std::fs::read_dir(root).into_iter().flatten().flatten()
        .filter_map(|e| {
            let m = e.metadata().ok()?.modified().ok()?.duration_since(UNIX_EPOCH).ok()?.as_nanos();
            Some(format!("{}:{m}", e.file_name().to_string_lossy()))
        }).collect();
    items.sort();
    items.truncate(80);
    sha16(format!("{}|{}", root.display(), items.join("|")).as_bytes())
}

struct StdioServer {
    name: String,
    command: String,
    args: Vec<String>,
    env: HashMap<String, String>,
    cwd: PathBuf,
    io: AsyncMutex<Option<(Child, ChildStdin, BufReader<ChildStdout>)>>,
    tools: Mutex<Vec<Value>>,
    status: Mutex<String>,
}

impl StdioServer {
    fn new(name: String, command: String, args: Vec<String>, env: HashMap<String, String>, cwd: PathBuf) -> Self {
        Self { name, command, args, env, cwd, io: AsyncMutex::new(None), tools: Mutex::new(Vec::new()), status: Mutex::new("not started".into()) }
    }

    async fn ensure_started(&self) -> Result<(), String> {
        let mut guard = self.io.lock().await;
        if let Some((ref mut ch, _, _)) = *guard {
            if ch.try_wait().map_err(|e| e.to_string())?.is_none() { return Ok(()); }
        }
        let mut cmd = if cfg!(windows) && !self.command.to_lowercase().ends_with(".exe") && !self.command.contains('\\') && !self.command.contains('/') {
            let mut c = Command::new("cmd");
            c.arg("/c").arg(&self.command).args(&self.args);
            c
        } else {
            let mut c = Command::new(&self.command);
            c.args(&self.args);
            c
        };
        cmd.current_dir(&self.cwd).envs(&self.env)
            .stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
        #[cfg(windows)] {
            cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
        }
        let mut child = cmd.spawn().map_err(|e| format!("spawn {} failed: {e}", self.name))?;
        let stdin = child.stdin.take().ok_or("missing stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("missing stdout")?);
        *guard = Some((child, stdin, stdout));
        drop(guard);

        let _ = self.rpc("initialize", Some(json!({
            "protocolVersion": "2024-11-05", "capabilities": {},
            "clientInfo": {"name": "qee-v1", "version": "1.0"}
        })), 25).await?;
        self.notify("notifications/initialized", None).await?;
        let list = self.rpc("tools/list", None, 20).await?;
        let tools = list["result"]["tools"].as_array().cloned().unwrap_or_default();
        let n = tools.len();
        *self.tools.lock().unwrap() = tools;
        *self.status.lock().unwrap() = format!("ok ({n} tools)");
        Ok(())
    }

    async fn notify(&self, method: &str, params: Option<Value>) -> Result<(), String> {
        let mut guard = self.io.lock().await;
        let Some((_, ref mut stdin, _)) = *guard else { return Err("not running".into()); };
        let mut msg = json!({"jsonrpc": "2.0", "method": method});
        if let Some(p) = params { msg["params"] = p; }
        let line = format!("{msg}\n");
        stdin.write_all(line.as_bytes()).await.map_err(|e| e.to_string())?;
        stdin.flush().await.map_err(|e| e.to_string())
    }

    async fn rpc(&self, method: &str, params: Option<Value>, secs: u64) -> Result<Value, String> {
        let mut guard = self.io.lock().await;
        let Some((_, ref mut stdin, ref mut stdout)) = *guard else { return Err("not running".into()); };
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let mut msg = json!({"jsonrpc": "2.0", "id": id, "method": method});
        if let Some(p) = params { msg["params"] = p; }
        let line = format!("{msg}\n");
        stdin.write_all(line.as_bytes()).await.map_err(|e| e.to_string())?;
        stdin.flush().await.map_err(|e| e.to_string())?;

        timeout(Duration::from_secs(secs), async {
            let mut buf = String::new();
            loop {
                buf.clear();
                let n = stdout.read_line(&mut buf).await.map_err(|e| e.to_string())?;
                if n == 0 { return Err(format!("{} closed stdout", self.name)); }
                let t = buf.trim();
                if !t.starts_with('{') { continue; }
                if let Ok(v) = serde_json::from_str::<Value>(t) {
                    if v["id"].as_u64() == Some(id) { return Ok(v); }
                }
            }
        }).await.map_err(|_| format!("{} timed out on {method}", self.name))?
    }
}

pub struct Qee {
    db: Mutex<Connection>,
    servers: Vec<Arc<StdioServer>>,
    tool_owner: Mutex<HashMap<String, usize>>,
    blocked_retries: AtomicU64,
    loop_interventions: AtomicU64,
}

impl Qee {
    pub fn init() -> Result<Arc<Self>, Box<dyn std::error::Error>> {
        let db = Connection::open(ws().join("qee.db"))?;
        db.execute_batch(
            "PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS qee_tool_cache (
               cache_key TEXT PRIMARY KEY, tool_name TEXT NOT NULL, target TEXT NOT NULL,
               result_json TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL);
             CREATE TABLE IF NOT EXISTS qee_failure_memory (
               sig_hash TEXT PRIMARY KEY, tool_name TEXT NOT NULL,
               error_text TEXT NOT NULL, count INTEGER NOT NULL DEFAULT 1, last_at REAL NOT NULL);
             CREATE TABLE IF NOT EXISTS qee_call_history (
               id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, tool_name TEXT NOT NULL,
               args_hash TEXT NOT NULL, op_kind TEXT NOT NULL, target TEXT NOT NULL, ok INTEGER NOT NULL, ts REAL NOT NULL);
             CREATE TABLE IF NOT EXISTS qee_task_ledger (
               session_id TEXT PRIMARY KEY, files_touched TEXT NOT NULL DEFAULT '[]',
               checks_passed TEXT NOT NULL DEFAULT '[]', last_edit_at REAL NOT NULL DEFAULT 0,
               last_verify_at REAL NOT NULL DEFAULT 0, updated_at REAL NOT NULL);"
        )?;

        let root = ws().parent().map(|p| p.to_path_buf()).unwrap_or_else(ws);
        let mut servers = Vec::new();
        if let Ok(raw) = std::fs::read_to_string(root.join("mcp_servers.json")) {
            if let Ok(cfg) = serde_json::from_str::<Value>(&raw) {
                if let Some(map) = cfg["mcpServers"].as_object() {
                    for (name, spec) in map {
                        if name == "terminal" { continue; } // handled in-process by tools::mcp
                        let Some(command) = spec["command"].as_str() else { continue };
                        let mut args: Vec<String> = spec["args"].as_array().into_iter().flatten()
                            .filter_map(|v| v.as_str().map(str::to_string)).collect();
                        if name == "serena" && !args.iter().any(|a| a == "--project") {
                            args.push("--project".into());
                            args.push(root.to_string_lossy().into_owned());
                        }
                        let env: HashMap<String, String> = spec["env"].as_object().into_iter().flatten()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string()))).collect();
                        servers.push(Arc::new(StdioServer::new(name.clone(), command.to_string(), args, env, root.clone())));
                    }
                }
            }
        }
        Ok(Arc::new(Self {
            db: Mutex::new(db),
            servers,
            tool_owner: Mutex::new(HashMap::new()),
            blocked_retries: AtomicU64::new(0),
            loop_interventions: AtomicU64::new(0),
        }))
    }

    pub async fn warmup(&self) {
        for (idx, srv) in self.servers.iter().enumerate() {
            match srv.ensure_started().await {
                Ok(()) => {
                    let mut owners = self.tool_owner.lock().unwrap();
                    for t in srv.tools.lock().unwrap().iter() {
                        if let Some(n) = t["name"].as_str() { owners.entry(n.to_string()).or_insert(idx); }
                    }
                    println!("[qee] MCP '{}' ready ({})", srv.name, *srv.status.lock().unwrap());
                }
                Err(e) => {
                    *srv.status.lock().unwrap() = format!("degraded: {e}");
                    eprintln!("[qee] [QEE_DEGRADED_MODE] MCP '{}' failed: {e}", srv.name);
                }
            }
        }
    }

    async fn all_tools(&self) -> Vec<Value> {
        let mut merged = Vec::new();
        let mut seen = HashSet::new();
        if let Some(r) = tools::mcp(&json!({"jsonrpc":"2.0","id":1,"method":"tools/list","params":{}}), true).await {
            for t in r["result"]["tools"].as_array().into_iter().flatten() {
                if let Some(n) = t["name"].as_str() { seen.insert(n.to_string()); }
                merged.push(t.clone());
            }
        }
        for (idx, srv) in self.servers.iter().enumerate() {
            if srv.tools.lock().unwrap().is_empty() { let _ = srv.ensure_started().await; }
            let list = srv.tools.lock().unwrap().clone();
            let mut owners = self.tool_owner.lock().unwrap();
            for t in list {
                if let Some(n) = t["name"].as_str() {
                    if seen.insert(n.to_string()) {
                        owners.insert(n.to_string(), idx);
                        merged.push(t);
                    }
                }
            }
        }
        merged
    }

    fn detect_loop(&self, session_id: &str, tool_name: &str, args_hash: &str, op_kind: &str, target: &str) -> Option<String> {
        let db = self.db.lock().unwrap();
        let mut stmt = db.prepare("SELECT tool_name, args_hash, op_kind, target, ok FROM qee_call_history WHERE session_id = ?1 ORDER BY id DESC LIMIT 10").ok()?;
        let rows: Vec<(String, String, String, String, i64)> = stmt.query_map([session_id], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        }).ok()?.flatten().collect();

        let streak = rows.iter().take_while(|(t, h, _, _, _)| t == tool_name && h == args_hash).count();
        if streak >= 2 {
            return Some(format!("[QEE_LOOP_DETECTED] '{tool_name}' already ran {streak} times with identical args. Reuse the prior output or change strategy."));
        }
        if (op_kind == "edit" || op_kind == "exec") && rows.len() >= 6 && !target.is_empty() {
            let failed_execs = rows[..6].iter().filter(|(_, _, op, _, ok)| op == "exec" && *ok == 0).count();
            let edits_same = rows[..6].iter().filter(|(_, _, op, tgt, _)| op == "edit" && tgt == target).count();
            if failed_execs >= 2 && edits_same >= 2 {
                return Some(format!("[QEE_SEMANTIC_LOOP] Repeated edit->fail cycle on '{target}'. Inspect symbols/dependencies with Serena (`find_symbol`) or Graphify (`query_graph`) before editing again."));
            }
        }
        None
    }

    fn update_ledger(&self, session_id: &str, op_kind: &str, target: &str, label: &str, ok: bool) -> (usize, bool) {
        let t = now();
        let db = self.db.lock().unwrap();
        let row: Option<(String, String, f64, f64)> = db.query_row(
            "SELECT files_touched, checks_passed, last_edit_at, last_verify_at FROM qee_task_ledger WHERE session_id = ?1",
            [session_id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)),
        ).optional().ok().flatten();
        let (mut files, mut passed, mut last_edit, mut last_verify) = match row {
            Some((f, p, le, lv)) => (
                serde_json::from_str::<Vec<String>>(&f).unwrap_or_default(),
                serde_json::from_str::<Vec<String>>(&p).unwrap_or_default(),
                le, lv,
            ),
            None => (Vec::new(), Vec::new(), 0.0, 0.0),
        };
        if op_kind == "edit" && !target.is_empty() && !files.contains(&target.to_string()) { files.push(target.to_string()); }
        if op_kind == "edit" && ok { last_edit = t; }
        if op_kind == "exec" && ok {
            let entry: String = label.chars().take(120).collect();
            if !passed.contains(&entry) { passed.push(entry); }
            last_verify = t;
        }
        let _ = db.execute(
            "INSERT INTO qee_task_ledger(session_id, files_touched, checks_passed, last_edit_at, last_verify_at, updated_at)
             VALUES (?1,?2,?3,?4,?5,?6)
             ON CONFLICT(session_id) DO UPDATE SET files_touched=excluded.files_touched, checks_passed=excluded.checks_passed,
               last_edit_at=excluded.last_edit_at, last_verify_at=excluded.last_verify_at, updated_at=excluded.updated_at",
            params![session_id, json!(files).to_string(), json!(passed).to_string(), last_edit, last_verify, t],
        );
        (files.len(), !files.is_empty() && last_verify > last_edit && !passed.is_empty())
    }

    async fn forward_tool(&self, tool_name: &str, args: &Value) -> Value {
        let owner = { self.tool_owner.lock().unwrap().get(tool_name).copied() };
        if let Some(idx) = owner {
            let srv = &self.servers[idx];
            if let Err(e) = srv.ensure_started().await {
                return json!({"result": {"content": [{"type": "text", "text": format!("[QEE_DEGRADED_MODE] MCP '{}' unavailable: {e}", srv.name)}], "isError": true}});
            }
            match srv.rpc("tools/call", Some(json!({"name": tool_name, "arguments": args})), 120).await {
                Ok(v) => {
                    if tool_name == "activate_project" {
                        if let Ok(list) = srv.rpc("tools/list", None, 15).await {
                            let tools = list["result"]["tools"].as_array().cloned().unwrap_or_default();
                            let mut owners = self.tool_owner.lock().unwrap();
                            for t in &tools { if let Some(n) = t["name"].as_str() { owners.insert(n.to_string(), idx); } }
                            *srv.tools.lock().unwrap() = tools;
                        }
                    }
                    v
                }
                Err(e) => json!({"result": {"content": [{"type": "text", "text": format!("[QEE_DEGRADED_MODE] {e}")}], "isError": true}}),
            }
        } else {
            tools::mcp(&json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":tool_name,"arguments":args}}), true)
                .await.unwrap_or_else(|| json!({"error": {"code": -32601, "message": format!("Unknown tool: {tool_name}")}}))
        }
    }

    pub async fn dispatch(&self, session_id: &str, req: &Value) -> Option<Value> {
        let id = req.get("id")?.clone();
        let method = req["method"].as_str().unwrap_or("");
        let params = &req["params"];
        match method {
            "initialize" => Some(json!({"jsonrpc":"2.0","id":id,"result":{
                "protocolVersion":"2024-11-05","capabilities":{"tools":{"listChanged":true},"prompts":{}},
                "serverInfo":{"name":"qee-v1-rust","version":"1.0.0"}}})),
            "tools/list" => Some(json!({"jsonrpc":"2.0","id":id,"result":{"tools": self.all_tools().await}})),
            "prompts/list" => tools::mcp(req, true).await,
            "tools/call" => {
                let tool_name = params["name"].as_str().unwrap_or("");
                let args = if params["arguments"].is_object() { params["arguments"].clone() } else { json!({}) };
                let args_hash = sha16(args.to_string().as_bytes());
                let target = extract_target(&args);
                let op_kind = classify_op(tool_name);
                let state_hash = target_state_hash(&tools::active_folder(), &target);

                if let Some(msg) = self.detect_loop(session_id, tool_name, &args_hash, op_kind, &target) {
                    self.loop_interventions.fetch_add(1, Ordering::Relaxed);
                    return Some(json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":msg}],"isError":true}}));
                }

                let sig_hash = sha16(format!("{tool_name}|{args_hash}|{state_hash}").as_bytes());
                if op_kind == "exec" || op_kind == "edit" {
                    let prev: Option<(String, i64)> = self.db.lock().unwrap().query_row(
                        "SELECT error_text, count FROM qee_failure_memory WHERE sig_hash = ?1", [&sig_hash],
                        |r| Ok((r.get(0)?, r.get(1)?)),
                    ).optional().ok().flatten();
                    if let Some((err_txt, cnt)) = prev {
                        self.blocked_retries.fetch_add(1, Ordering::Relaxed);
                        let msg = format!("[QEE_FAILURE_MEMORY] Blocked identical retry #{} of '{tool_name}' (state unchanged: {state_hash}). Prior error: {}", cnt + 1, err_txt.chars().take(240).collect::<String>());
                        return Some(json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":msg}],"isError":true}}));
                    }
                }

                let cache_key = sig_hash.clone();
                if op_kind == "read" || op_kind == "symbol" {
                    let cached: Option<String> = self.db.lock().unwrap().query_row(
                        "SELECT result_json FROM qee_tool_cache WHERE cache_key = ?1", [&cache_key], |r| r.get(0),
                    ).optional().ok().flatten();
                    if let Some(raw) = cached {
                        if let Ok(mut v) = serde_json::from_str::<Value>(&raw) {
                            let _ = self.db.lock().unwrap().execute("UPDATE qee_tool_cache SET hits = hits + 1 WHERE cache_key = ?1", [&cache_key]);
                            let _ = self.db.lock().unwrap().execute("INSERT INTO qee_call_history(session_id,tool_name,args_hash,op_kind,target,ok,ts) VALUES (?1,?2,?3,?4,?5,1,?6)",
                                params![session_id, tool_name, args_hash, op_kind, target, now()]);
                            v["id"] = id;
                            return Some(v);
                        }
                    }
                }

                let mut res = self.forward_tool(tool_name, &args).await;
                let (is_err, err_text) = is_error_result(&res);
                {
                    let db = self.db.lock().unwrap();
                    let _ = db.execute("INSERT INTO qee_call_history(session_id,tool_name,args_hash,op_kind,target,ok,ts) VALUES (?1,?2,?3,?4,?5,?6,?7)",
                        params![session_id, tool_name, args_hash, op_kind, target, if is_err { 0 } else { 1 }, now()]);
                    if is_err {
                        let _ = db.execute("INSERT INTO qee_failure_memory(sig_hash,tool_name,error_text,count,last_at) VALUES (?1,?2,?3,1,?4) ON CONFLICT(sig_hash) DO UPDATE SET count=count+1,error_text=excluded.error_text,last_at=excluded.last_at",
                            params![sig_hash, tool_name, err_text.chars().take(600).collect::<String>(), now()]);
                    } else {
                        if op_kind == "read" || op_kind == "symbol" {
                            let _ = db.execute("INSERT INTO qee_tool_cache(cache_key,tool_name,target,result_json,hits,created_at) VALUES (?1,?2,?3,?4,0,?5) ON CONFLICT(cache_key) DO UPDATE SET result_json=excluded.result_json,created_at=excluded.created_at",
                                params![cache_key, tool_name, target, res.to_string(), now()]);
                        }
                        if op_kind == "edit" || op_kind == "exec" {
                            if target.is_empty() { let _ = db.execute("DELETE FROM qee_tool_cache", []); }
                            else { let _ = db.execute("DELETE FROM qee_tool_cache WHERE target = ?1 OR target = ''", [&target]); }
                        }
                    }
                }
                let (touched, verified) = self.update_ledger(session_id, op_kind, &target, args["command"].as_str().unwrap_or(tool_name), !is_err);
                if !is_err {
                    if let Some(arr) = res["result"]["content"].as_array_mut() {
                        if op_kind == "exec" && verified {
                            arr.push(json!({"type":"text","text":format!("\n[QEE_VERIFIED] Check passed after edits ({touched} files touched). If requirements are met, stop calling tools and summarize.")}));
                        } else if tool_name == "read_file" && arr.iter().filter_map(|c| c["text"].as_str()).map(str::len).sum::<usize>() > 4500 {
                            arr.push(json!({"type":"text","text":"\n[QEE_HINT] Large file read (>4.5K chars). Prefer `find_symbol` (Serena) or `ctx_execute` (Context Mode)."}));
                        }
                    }
                }
                res["id"] = id;
                Some(res)
            }
            _ => tools::mcp(req, true).await,
        }
    }

    pub fn stats(&self) -> Value {
        let db = self.db.lock().unwrap();
        let (cached, hits): (i64, i64) = db.query_row("SELECT COUNT(*), COALESCE(SUM(hits),0) FROM qee_tool_cache", [], |r| Ok((r.get(0)?, r.get(1)?))).unwrap_or((0, 0));
        let failures: i64 = db.query_row("SELECT COUNT(*) FROM qee_failure_memory", [], |r| r.get(0)).unwrap_or(0);
        let calls: i64 = db.query_row("SELECT COUNT(*) FROM qee_call_history", [], |r| r.get(0)).unwrap_or(0);
        let srvs: Value = self.servers.iter().map(|s| (s.name.clone(), Value::String(s.status.lock().unwrap().clone()))).collect::<serde_json::Map<String, Value>>().into();
        json!({
            "qee": "v1-rust",
            "cached_entries": cached,
            "cache_hits": hits,
            "failure_entries": failures,
            "total_calls": calls,
            "blocked_retries": self.blocked_retries.load(Ordering::Relaxed),
            "loop_interventions": self.loop_interventions.load(Ordering::Relaxed),
            "mcp_servers": srvs,
        })
    }
}
