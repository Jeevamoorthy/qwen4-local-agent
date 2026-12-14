//! Localhost proxy in front of llama-server: persistence, tool spill, compaction, UI addon, HTTP MCP.
use crate::tools::{self, ws};
use axum::{body::{Body, Bytes}, extract::{DefaultBodyLimit, Query, Request, State}, http::{header, HeaderMap, Method, StatusCode, Uri},
    middleware::{self, Next}, response::{IntoResponse, Response}, routing::{get, post}, Json, Router};
use rusqlite::{params, Connection, OptionalExtension};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, sync::{Arc, LazyLock, Mutex}, time::{SystemTime, UNIX_EPOCH}};

const ADDON: &str = include_str!("addon.html");
const SPILL_AT: usize = 6000;
const RESERVE_GEN: usize = 4096;
const OPEN: &str = "<work_in_progress_summary>";
const CLOSE: &str = "</work_in_progress_summary>";
const PLUGIN_RULE: &str = "[STRICT_PLUGIN_RULE]\nWhen the user gives a GitHub/Git URL to install or set up a plugin:\n\
1. NEVER manually curl, fetch release JSONs, or read full READMEs across multiple turns.\n\
2. Immediately call `install_plugin` (`{\"url\": \"<git_url>\", \"install_deps\": true}`) in ONE step.\n\
3. Only after installation, report the installed path/binary and any MCP config needed, then stop.";

struct App { db: Mutex<Connection>, http: reqwest::Client, upstream: String, qee: Arc<crate::qee::Qee> }
type S = State<Arc<App>>;

fn now() -> f64 { SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs_f64() }
fn hex(b: &[u8]) -> String { b.iter().take(16).map(|x| format!("{x:02x}")).collect() }
fn role(m: &Value) -> &str { m["role"].as_str().unwrap_or("") }
/// Text of a message; image parts are skipped so base64 never reaches counts or summaries.
fn text(m: &Value) -> String {
    match &m["content"] {
        Value::String(s) => s.clone(),
        Value::Array(a) => a.iter().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"),
        _ => String::new(),
    }
}
fn redact(s: &str) -> String {
    static RE: LazyLock<regex::Regex> = LazyLock::new(|| regex::Regex::new(
        r#"(?i)(api[_-]?key|token|secret|password)\s*[:=]\s*['"]?[A-Za-z0-9_\-.]{12,}['"]?"#).unwrap());
    RE.replace_all(s, "$1=[REDACTED]").into_owned()
}

/// Expand /plugin commands in EVERY user turn, so history stays byte-identical and the KV cache keeps hitting.
fn prepare(msgs: &mut Vec<Value>) {
    for m in msgs.iter_mut().filter(|m| role(m) == "user") {
        let Some(raw) = m["content"].as_str().map(str::to_string) else { continue };
        if raw.contains("[Plugin: ") { continue; }
        let trimmed = raw.trim();
        let mut found: Vec<(String, Value)> = Vec::new();
        for tok in trimmed.split_whitespace() {
            let Some(cand) = tok.strip_prefix('/') else { continue };
            let name = cand.trim_end_matches(|c: char| ",.;:!?)]}".contains(c));
            if name.is_empty() || name.contains('/') || name.contains('\\') { continue; }
            if let Some(e) = tools::find_plugin(name) {
                let key = name.to_ascii_lowercase();
                if !found.iter().any(|(k, _)| k == &key) { found.push((key, e)); }
            }
        }
        if found.is_empty() { continue; }
        if found.len() == 1 && trimmed.starts_with('/') {
            let rest = trimmed.trim_start_matches('/');
            let (_, task) = rest.split_once(' ').unwrap_or((rest, ""));
            m["content"] = tools::plugin_prompt(&found[0].1, task.trim()).into();
        } else {
            let blocks: Vec<String> = found.iter().map(|(_, e)| tools::plugin_prompt(e, "")).collect();
            m["content"] = format!("{}\n\n{}", trimmed, blocks.join("\n\n")).into();
        }
    }
    if !msgs.iter().any(|m| role(m) == "system" && text(m).contains("[STRICT_PLUGIN_RULE]")) {
        match msgs.first_mut() {
            Some(m) if role(m) == "system" && m["content"].is_string() =>
                m["content"] = format!("{}\n\n{PLUGIN_RULE}", text(m).trim_end()).into(),
            _ => msgs.insert(0, json!({"role": "system", "content": PLUGIN_RULE})),
        }
    }
    let cwd_rule = format!(
        "[ACTIVE_WORKING_DIRECTORY]\nThe user's selected project working directory is: {}\n\
        ALWAYS save, create, edit, and run session code/files inside this directory (ignore any default server process CWD).",
        tools::active_folder().display()
    );
    if let Some(m) = msgs.first_mut().filter(|m| role(m) == "system" && m["content"].is_string()) {
        let cur = text(m);
        let cleaned = match cur.find("[ACTIVE_WORKING_DIRECTORY]") {
            Some(idx) => cur[..idx].trim_end(),
            None => cur.trim_end(),
        };
        m["content"] = format!("{cleaned}\n\n{cwd_rule}").into();
    }
}

/// Deterministic truncation of large tool results; the full text goes to disk.
fn spill(msgs: &mut [Value]) {
    for m in msgs.iter_mut().filter(|m| role(m) == "tool") {
        let Some(c) = m["content"].as_str() else { continue };
        // byte length is always >= char count, so this cheap check lets the (vast majority of)
        // small tool outputs skip the char-boundary scan below entirely.
        if c.len() <= SPILL_AT || c.contains("; full output saved to ") { continue; }
        // one pass over the string instead of three (count, then take, then skip);
        // char boundary offsets are collected once and reused for both the head and tail slices.
        let idx: Vec<usize> = c.char_indices().map(|(i, _)| i).collect();
        let n = idx.len();
        if n <= SPILL_AT { continue; }
        let path = ws().join("tool_outputs").join(format!("tool_{}.txt", hex(&Sha256::digest(c))));
        if !path.exists() && std::fs::write(&path, c).is_err() { continue; } // never truncate what we failed to save
        let head = &c[..idx[2500]];
        let tail = &c[idx[n - 1500]..];
        m["content"] = format!("{head}\n\n... [TRUNCATED {n} chars; full output saved to {}] ...\n\n{tail}", path.display()).into();
    }
}

/// h[i] identifies the conversation prefix ending at message i.
fn chain(msgs: &[Value]) -> Vec<String> {
    let mut prev = String::new();
    msgs.iter().map(|m| {
        prev = hex(&Sha256::digest(format!("{prev}{m}")));
        prev.clone()
    }).collect()
}

/// `hashes` must line up 1:1 with `non_sys` (see `chain`); callers that already computed it
/// for this exact non-system slice should pass it in rather than paying for a second SHA-256 pass.
fn persist(app: &App, sid: &str, non_sys: &[Value], hashes: &[String]) -> rusqlite::Result<()> {
    let mut db = app.db.lock().unwrap();
    let tx = db.transaction()?;
    tx.execute("INSERT OR IGNORE INTO sessions (id, created_at, title) VALUES (?1, ?2, 'Session')", params![sid, now()])?;
    for (m, h) in non_sys.iter().zip(hashes) {
        if tx.execute("INSERT OR IGNORE INTO seen (session_id, hash) VALUES (?1, ?2)", params![sid, h])? == 1 {
            tx.execute("INSERT INTO messages (session_id, role, content, tool_calls_json, tool_call_id, created_at) VALUES (?1,?2,?3,?4,?5,?6)",
                params![sid, role(m), redact(&text(m)), m.get("tool_calls").map(|t| redact(&t.to_string())), m["tool_call_id"].as_str(), now()])?;
        }
    }
    tx.commit()
}

/// Index where the verbatim tail starts; never separates tool results from their call.
fn split_at(msgs: &[Value], keep: usize) -> usize {
    let mut cut = msgs.len().saturating_sub(keep);
    while cut > 0 && role(&msgs[cut]) == "tool" { cut -= 1; }
    cut
}

/// Rebuild: one leading system message (Qwen templates reject a second one) + tail with a user turn.
fn assemble(sys: &[Value], summary: &str, non_sys: &[Value], cut: usize) -> Vec<Value> {
    let block = format!("{OPEN}\n{summary}\n{CLOSE}");
    let mut base = sys.iter().map(text).collect::<Vec<_>>().join("\n\n");
    if !base.is_empty() { base += "\n\n"; }
    let mut out = vec![json!({"role": "system", "content": base + &block})];
    if !non_sys[cut..].iter().any(|m| role(m) == "user") {
        out.extend(non_sys[..cut].iter().rev().find(|m| role(m) == "user").cloned());
    }
    out.extend_from_slice(&non_sys[cut..]);
    out
}

async fn upstream(app: &App, path: &str, body: &Value) -> Result<Value, String> {
    let r = app.http.post(format!("{}{path}", app.upstream)).json(body).send().await.map_err(|e| e.to_string())?;
    r.error_for_status().map_err(|e| e.to_string())?.json().await.map_err(|e| e.to_string())
}

/// Context size the server is actually running with (the supervisor may lower it on recovery).
async fn ctx_size(app: &App) -> usize {
    static CACHED: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    if let Some(&n) = CACHED.get() { return n; }
    if let Some(n) = std::env::var("CTX_SIZE").ok().and_then(|s| s.parse().ok()) {
        let _ = CACHED.set(n);
        return n;
    }
    let props: Option<Value> = match app.http.get(format!("{}/props", app.upstream)).send().await {
        Ok(r) => r.json().await.ok(), Err(_) => None,
    };
    if let Some(n) = props.and_then(|p| p["default_generation_settings"]["n_ctx"].as_u64()) {
        let n = n as usize;
        let _ = CACHED.set(n);
        return n;
    }
    16_384
}

async fn count_tokens(app: &App, msgs: &[Value], tools: &Value) -> usize {
    let exact = async {
        let r = upstream(app, "/apply-template", &json!({"messages": msgs, "tools": tools})).await?;
        let t = upstream(app, "/tokenize", &json!({"content": r["prompt"], "add_special": true})).await?;
        t["tokens"].as_array().map(Vec::len).ok_or_else(|| "no tokens".to_string())
    };
    RESERVE_GEN + exact.await.unwrap_or_else(|_| (msgs.iter().map(|m| text(m).len()).sum::<usize>() + tools.to_string().len()) / 3)
}

async fn summarize(app: &App, blocks: &[String]) -> Result<String, String> {
    let prompt = format!("Compress this conversation/work segment into a dense structured summary. \
        Preserve: decisions, file paths, constraints, completed work, unresolved errors, and pending actions.\n\n{}", blocks.join("\n"));
    let r = upstream(app, "/v1/chat/completions", &json!({"messages": [{"role": "user", "content": prompt}], "max_tokens": 900,
        "temperature": 0.1, "reasoning_budget": 0, "chat_template_kwargs": {"enable_thinking": false}})).await?;
    let s = r["choices"][0]["message"]["content"].as_str().unwrap_or("").trim().to_string();
    if s.is_empty() { Err("empty summary".into()) } else { Ok(s) } // never replace history with nothing
}

/// Returns true if `msgs` was rewritten. Summaries are cached by prefix hash and reused on later turns.
/// `hashes_hint`, when given, must be the chain for exactly this `msgs`' non-system messages
/// (callers in `chat` already compute it once for `persist`); otherwise it is computed here.
async fn compact(app: &App, msgs: &mut Vec<Value>, tools: &Value, force: bool, hashes_hint: Option<&[String]>) -> bool {
    let (mut sys, non_sys): (Vec<Value>, Vec<Value>) = msgs.iter().cloned().partition(|m| role(m) == "system");
    let hashes = match hashes_hint {
        Some(h) if h.len() == non_sys.len() => h.to_vec(),
        _ => chain(&non_sys),
    };

    // A summary already inside the system prompt (client kept a compacted history) is folded into the next one.
    let mut prior = String::new();
    for m in &mut sys {
        let t = text(m);
        if let Some((a, b)) = t.split_once(OPEN).and_then(|(a, r)| r.split_once(CLOSE).map(|(s, z)| { prior = s.trim().into(); (a, z) })) {
            m["content"] = format!("{a}{b}").trim().into();
        }
    }
    let cached = {
        let db = app.db.lock().unwrap();
        (0..hashes.len()).rev().find_map(|i| db.query_row("SELECT summary FROM prefix_summaries WHERE hash = ?1", [&hashes[i]], |r| r.get::<_, String>(0))
            .optional().ok().flatten().map(|s| (i + 1, s)))
    };
    let (mut done, mut changed) = (0, false);
    if let Some((cut, s)) = cached {
        *msgs = assemble(&sys, &s, &non_sys, cut);
        (done, prior, changed) = (cut, s, true);
    }

    let trigger = ctx_size(app).await * 3 / 4;
    if !force {
        let chars: usize = msgs.iter().map(|m| text(m).len() + m["tool_calls"].to_string().len()
            + m["content"].as_array().map_or(0, |a| a.iter().filter(|p| p["type"] != "text").count() * 4000)).sum();
        if chars + tools.to_string().len() < trigger * 2 || count_tokens(app, msgs, tools).await < trigger { return changed; }
    }
    let cut = split_at(&non_sys, 4);
    if cut <= done { return changed; }

    let blocks: Vec<String> = non_sys[done..cut].iter().map(|m| {
        let mut c = text(m);
        if let Some(t) = m.get("tool_calls") { c += &format!(" [ToolCalls: {}]", t.to_string().chars().take(600).collect::<String>()); }
        format!("{}: {}", role(m).to_uppercase(), c.chars().take(2000).collect::<String>())
    }).collect();
    let result = async {
        let mut parts = if prior.is_empty() { vec![] } else { vec![prior.clone()] };
        for chunk in blocks.chunks(12) { parts.push(summarize(app, chunk).await?); }
        if parts.len() > 2 { summarize(app, &parts).await } else { Ok(parts.join("\n---\n")) }
    }.await;
    match result {
        Ok(s) => {
            let _ = app.db.lock().unwrap().execute("INSERT OR REPLACE INTO prefix_summaries (hash, summary, created_at) VALUES (?1,?2,?3)",
                params![hashes[cut - 1], s, now()]);
            *msgs = assemble(&sys, &s, &non_sys, cut);
            changed = true;
        }
        Err(e) => eprintln!("compaction skipped: {e}"),
    }
    changed
}

fn fail(code: StatusCode, e: impl ToString) -> Response { (code, Json(json!({"error": e.to_string()}))).into_response() }

fn pass(r: reqwest::Response) -> Response {
    let mut b = Response::builder().status(r.status().as_u16());
    for (k, v) in r.headers() {
        if !["transfer-encoding", "connection", "content-length", "access-control-allow-origin"].contains(&k.as_str()) {
            b = b.header(k.as_str(), v.as_bytes());
        }
    }
    b.body(Body::from_stream(r.bytes_stream())).unwrap()
}

/// Enforce Qwen4 thinking vs. non-thinking sampling profiles and prompt-cache reuse.
fn apply_decode_health_guard(payload: &mut Value, msgs: &[Value]) {
    let Some(obj) = payload.as_object_mut() else { return };
    obj.entry("cache_prompt").or_insert_with(|| json!(true));
    let explicit = obj.get("chat_template_kwargs").and_then(|k| k["enable_thinking"].as_bool());
    let last = msgs.last();
    let needs_thinking = explicit.unwrap_or_else(|| {
        let Some(m) = last else { return false };
        if role(m) != "user" { return false; }
        let t = text(m).to_ascii_lowercase();
        t.len() > 220 || ["architect", "refactor", "debug", "plan", "design", "crash", "security", "race", "analyze"]
            .iter().any(|kw| t.contains(kw))
    });
    let kwargs = obj.entry("chat_template_kwargs").or_insert_with(|| json!({}));
    if let Some(k) = kwargs.as_object_mut() {
        k.entry("enable_thinking").or_insert_with(|| json!(needs_thinking));
    }
    if needs_thinking {
        obj.entry("temperature").or_insert_with(|| json!(1.0));
        obj.entry("top_p").or_insert_with(|| json!(0.95));
        obj.entry("top_k").or_insert_with(|| json!(20));
        obj.entry("min_p").or_insert_with(|| json!(0.01));
        obj.entry("presence_penalty").or_insert_with(|| json!(0.0));
    } else {
        obj.entry("reasoning_budget").or_insert_with(|| json!(0));
        obj.entry("temperature").or_insert_with(|| json!(0.7));
        obj.entry("top_p").or_insert_with(|| json!(0.8));
        obj.entry("top_k").or_insert_with(|| json!(20));
        obj.entry("min_p").or_insert_with(|| json!(0.01));
        obj.entry("presence_penalty").or_insert_with(|| json!(1.5));
    }
}

/// Recover Qwen4 tool calls when the opening `<tool_call>` tag is dropped before `</tool_call>`.
fn repair_tool_calls(res: &mut Value) {
    let Some(choices) = res["choices"].as_array_mut() else { return };
    for ch in choices {
        let msg = &mut ch["message"];
        if msg["tool_calls"].as_array().is_some_and(|a| !a.is_empty()) { continue; }
        let Some(content) = msg["content"].as_str().map(str::to_string) else { continue };
        let Some(end_idx) = content.find("</tool_call>") else { continue };
        let before = &content[..end_idx];
        let (cut_at, parsed) = if let Some(start_idx) = before.rfind("<tool_call>") {
            let s = before[start_idx + "<tool_call>".len()..].trim();
            let Ok(v) = serde_json::from_str::<Value>(s) else { continue };
            (start_idx, v)
        } else {
            let Some(found) = before.match_indices('{').find_map(|(idx, _)| {
                serde_json::from_str::<Value>(before[idx..].trim()).ok().filter(|v| v["name"].is_string()).map(|v| (idx, v))
            }) else { continue };
            found
        };
        let Some(name) = parsed["name"].as_str() else { continue };
        let args = match &parsed["arguments"] {
            Value::String(s) => s.clone(),
            v @ Value::Object(_) => v.to_string(),
            _ => "{}".to_string(),
        };
        msg["tool_calls"] = json!([{
            "id": "call_repair_0",
            "type": "function",
            "function": { "name": name, "arguments": args }
        }]);
        let cleaned = format!("{}{}", content[..cut_at].trim_end(), content[end_idx + "</tool_call>".len()..].trim_start());
        msg["content"] = if cleaned.is_empty() { Value::Null } else { Value::String(cleaned) };
        ch["finish_reason"] = json!("tool_calls");
    }
}

async fn chat(State(app): S, headers: HeaderMap, Json(mut payload): Json<Value>) -> Response {
    let Some(mut msgs) = payload["messages"].as_array().cloned() else { return fail(StatusCode::BAD_REQUEST, "messages required") };
    prepare(&mut msgs);
    let given = headers.get("x-session-id").and_then(|v| v.to_str().ok()).map(String::from)
        .or_else(|| payload.as_object_mut().and_then(|o| o.remove("session_id")).and_then(|v| v.as_str().map(String::from)));
    let sid = given.unwrap_or_else(|| format!("ui-{}", hex(&Sha256::digest(
        msgs.iter().find(|m| role(m) != "system").unwrap_or(&Value::Null).to_string()))));
    spill(&mut msgs);
    // Computed once and reused: `persist` and `compact` both need the hash chain over the exact
    // same non-system slice of `msgs` at this point in the request, so hashing it twice (or three
    // times, on the context-overflow retry below) was pure wasted CPU on every single turn.
    let non_sys: Vec<Value> = msgs.iter().filter(|m| role(m) != "system").cloned().collect();
    let hashes = chain(&non_sys);
    if let Err(e) = persist(&app, &sid, &non_sys, &hashes) { eprintln!("persist failed: {e}"); }
    let tools = payload["tools"].clone();
    let original = msgs.clone();
    let mut compacted = compact(&app, &mut msgs, &tools, false, Some(&hashes)).await;
    apply_decode_health_guard(&mut payload, &msgs);

    for retry in [false, true] {
        payload["messages"] = msgs.clone().into();
        let r = match app.http.post(format!("{}/v1/chat/completions", app.upstream)).json(&payload).send().await {
            Ok(r) => r, Err(e) => return fail(StatusCode::BAD_GATEWAY, e),
        };
        if r.status() == 400 && !retry {
            let body = r.text().await.unwrap_or_default();
            if body.contains("context") {
                msgs = original.clone();
                if compact(&app, &mut msgs, &tools, true, Some(&hashes)).await { compacted = true; continue; }
            }
            return (StatusCode::BAD_REQUEST, [(header::CONTENT_TYPE, "application/json")], body).into_response();
        }
        if payload["stream"] == true || !r.status().is_success() { return pass(r); }
        return match r.json::<Value>().await {
            Ok(mut res) => {
                repair_tool_calls(&mut res);
                res["_proxy"] = json!({"session_id": sid, "compacted": compacted, "estimated_prompt_tokens": res["usage"]["prompt_tokens"]});
                Json(res).into_response()
            }
            Err(e) => fail(StatusCode::BAD_GATEWAY, e),
        };
    }
    unreachable!()
}

async fn compact_now(State(app): S, Json(p): Json<Value>) -> Response {
    let mut msgs = p["messages"].as_array().cloned().unwrap_or_default();
    spill(&mut msgs);
    let did = compact(&app, &mut msgs, &p["tools"], true, None).await;
    let tokens = count_tokens(&app, &msgs, &p["tools"]).await;
    Json(json!({"compacted": did, "messages": msgs, "tokens": tokens})).into_response()
}

fn rows(app: &App, sql: &str, p: impl rusqlite::Params, cols: &[&str]) -> rusqlite::Result<Vec<Value>> {
    let db = app.db.lock().unwrap();
    let mut st = db.prepare(sql)?;
    let out = st.query_map(p, |r| {
        let mut o = serde_json::Map::new();
        for (i, c) in cols.iter().enumerate() {
            o.insert(c.to_string(), match r.get_ref(i)? {
                rusqlite::types::ValueRef::Integer(n) => n.into(),
                rusqlite::types::ValueRef::Real(n) => n.into(),
                rusqlite::types::ValueRef::Text(t) => String::from_utf8_lossy(t).into_owned().into(),
                _ => Value::Null,
            });
        }
        Ok(Value::Object(o))
    })?.collect();
    out
}

async fn search(State(app): S, Query(q): Query<HashMap<String, String>>) -> Response {
    // quote every term so input like `foo-bar` or `a:b` is not parsed as FTS5 syntax
    let m = q.get("q").map_or("", |s| s).split_whitespace().map(|t| format!("\"{}\"", t.replace('"', "\"\""))).collect::<Vec<_>>().join(" ");
    if m.is_empty() { return Json(json!({"results": []})).into_response(); }
    match rows(&app, "SELECT rowid, session_id, role, substr(content,1,240) FROM messages_fts WHERE messages_fts MATCH ?1 LIMIT 15",
        [m], &["rowid", "session_id", "role", "snippet"]) {
        Ok(r) => Json(json!({"results": r})).into_response(),
        Err(e) => fail(StatusCode::INTERNAL_SERVER_ERROR, e),
    }
}

async fn api(State(app): S, method: Method, uri: Uri, body: Bytes) -> Response {
    let p: Value = serde_json::from_slice(&body).unwrap_or_default();
    let s = |k: &str| p[k].as_str().unwrap_or("").to_string();
    let result: Result<Value, String> = match (method.as_str(), uri.path()) {
        ("GET", "/api/folder") => Ok(json!({"active_folder": tools::active_folder()})),
        ("POST", "/api/folder") => tools::set_folder(&s("path")).map(|f| json!({"active_folder": f})),
        ("POST", "/api/folder/reset") => tools::set_folder(&ws().join("workspace").to_string_lossy()).map(|f| json!({"active_folder": f})),
        ("POST", "/api/folder/pick") => {
            let script = "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog; \
                if ($d.ShowDialog((New-Object System.Windows.Forms.Form -Property @{TopMost=$true})) -eq 'OK') { [Console]::OutputEncoding = [Text.Encoding]::UTF8; $d.SelectedPath }";
            match tools::run("powershell", &["-NoProfile", "-STA", "-Command", script], &ws(), 300).await {
                Ok((0, out)) if !out.trim().is_empty() => tools::set_folder(out.trim()).map(|f| json!({"active_folder": f})),
                Ok((0, _)) => Ok(json!({"active_folder": tools::active_folder(), "cancelled": true})),
                Ok((_, out)) => Err(out),
                Err(e) => Err(e),
            }
        }
        ("GET", "/api/projects") => {
            let mut items = vec![json!({"name": "workspace (default)", "path": ws().join("workspace")})];
            let home = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")).unwrap_or_default();
            let mut dirs: Vec<_> = std::fs::read_dir(std::path::Path::new(&home).join("Desktop")).into_iter().flatten().flatten()
                .filter(|e| e.path().is_dir()).collect();
            dirs.sort_by_key(|e| e.file_name());
            items.extend(dirs.iter().map(|e| json!({"name": e.file_name().to_string_lossy(), "path": e.path()})));
            Ok(json!({"projects": items, "active_folder": tools::active_folder()}))
        }
        ("GET", "/api/ctx") => Ok(json!({"ctx_size": ctx_size(&app).await})),
        ("POST", "/api/ctx") => {
            let ctx = p["ctx"].as_u64().unwrap_or(0) as usize;
            if !(4096..=1_048_576).contains(&ctx) {
                return fail(StatusCode::BAD_REQUEST, "ctx must be between 4096 and 1048576");
            }
            let root = ws().parent().map(|x| x.to_path_buf()).unwrap_or_else(ws);
            let sup = root.join("run_qwen4_supervisor.ps1");
            if !sup.exists() { return fail(StatusCode::BAD_REQUEST, "run_qwen4_supervisor.ps1 not found"); }
            let kill = "Get-CimInstance Win32_Process -Filter \"Name='powershell.exe'\" | Where-Object { $_.CommandLine -like '*run_qwen4_supervisor.ps1*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }; $p = Get-Process -Name llama-server -ErrorAction SilentlyContinue; if ($p) { $p | Stop-Process -Force -ErrorAction SilentlyContinue; $p | Wait-Process -Timeout 10 -ErrorAction SilentlyContinue }; Start-Sleep -Seconds 2";
            let _ = tools::run("powershell", &["-NoProfile", "-Command", kill], &root, 15).await;
            let log_dir = ws().join("logs");
            let _ = std::fs::create_dir_all(&log_dir);
            let out_s = std::fs::File::create(log_dir.join("bg_supervisor_ctx.out.log"))
                .map(std::process::Stdio::from).unwrap_or_else(|_| std::process::Stdio::null());
            let err_s = std::fs::File::create(log_dir.join("bg_supervisor_ctx.err.log"))
                .map(std::process::Stdio::from).unwrap_or_else(|_| std::process::Stdio::null());
            let mut cmd = std::process::Command::new("powershell.exe");
            let ctx_str = ctx.to_string();
            let sup_str = sup.to_string_lossy().to_string();
            let args = vec!["-NoProfile", "-ExecutionPolicy", "Bypass", "-WindowStyle", "Hidden", "-File", &sup_str, "-Port", "8079", "-SkipHash", "-SkipPreflightRam", "-FastBoot", "-CtxSize", &ctx_str];
            cmd.args(&args).current_dir(&root).stdout(out_s).stderr(err_s);
            #[cfg(windows)] {
                use std::os::windows::process::CommandExt;
                cmd.creation_flags(0x08000000); // CREATE_NO_WINDOW
            }
            cmd.spawn().map(|_| json!({"ok": true, "ctx_size": ctx})).map_err(|er| er.to_string())
        }
        ("GET", "/api/plugins") => Ok(json!({"plugins": tools::registry()})),
        ("POST", "/api/plugins/install") => tools::install_plugin(&s("url"), p["install_deps"].as_bool().unwrap_or(true)).await,
        ("POST", "/api/plugins/remove") => tools::remove_plugin(&s("name")).await.map(|ok| json!({"removed": ok})),
        ("GET", "/sessions") => rows(&app, "SELECT id, created_at, title FROM sessions ORDER BY created_at DESC LIMIT 20", [], &["id", "created_at", "title"])
            .map(|r| json!({"sessions": r})).map_err(|e| e.to_string()),
        ("POST", "/ledger/update") => app.db.lock().unwrap().execute(
            "INSERT INTO tool_execution_ledger (tool_call_id, session_id, tool_name, args_json, state, result_text, updated_at) VALUES (?1,?2,?3,?4,?5,?6,?7)
             ON CONFLICT(tool_call_id) DO UPDATE SET state=excluded.state, result_text=excluded.result_text, updated_at=excluded.updated_at",
            params![s("tool_call_id"), s("session_id"), s("tool_name"), redact(&p["args"].to_string()), s("state"), redact(&s("result_text")), now()])
            .map(|_| json!({"ok": true})).map_err(|e| e.to_string()),
        ("POST", "/ledger/check") => rows(&app, "SELECT state, result_text FROM tool_execution_ledger WHERE tool_call_id = ?1 AND session_id = ?2",
            params![s("tool_call_id"), s("session_id")], &["state", "result_text"])
            .map(|r| json!({"entry": r.first()})).map_err(|e| e.to_string()),
        _ => return fail(StatusCode::NOT_FOUND, "not found"),
    };
    match result { Ok(v) => Json(v).into_response(), Err(e) => fail(StatusCode::BAD_REQUEST, e) }
}

async fn http_mcp(State(app): S, headers: HeaderMap, Json(req): Json<Value>) -> Response {
    // auto-approve is for the same-origin WebUI; `guard` keeps other websites out
    let sid = headers.get("x-session-id").and_then(|v| v.to_str().ok()).unwrap_or("webui");
    match app.qee.dispatch(sid, &req).await { Some(r) => Json(r).into_response(), None => StatusCode::ACCEPTED.into_response() }
}

async fn qee_stats(State(app): S) -> Response { Json(app.qee.stats()).into_response() }

async fn health(State(app): S) -> Response {
    let up = async { app.http.get(format!("{}/health", app.upstream)).send().await?.error_for_status()?.json::<Value>().await };
    match up.await {
        Ok(u) => Json(json!({"proxy": "ok", "upstream": u, "ctx_size": ctx_size(&app).await})).into_response(),
        Err(e) => (StatusCode::SERVICE_UNAVAILABLE, Json(json!({"proxy": "ok", "upstream_error": e.to_string()}))).into_response(),
    }
}

async fn forward(State(app): S, req: Request) -> Response {
    let (parts, body) = req.into_parts();
    let path = parts.uri.path_and_query().map_or("/", |p| p.as_str());
    let Ok(body) = axum::body::to_bytes(body, 100 << 20).await else { return fail(StatusCode::PAYLOAD_TOO_LARGE, "body too large") };
    let mut r = app.http.request(parts.method.clone(), format!("{}{path}", app.upstream)).body(body);
    for k in [header::CONTENT_TYPE, header::ACCEPT, header::AUTHORIZATION] {
        if let Some(v) = parts.headers.get(&k) { r = r.header(k, v); }
    }
    let r = match r.send().await { Ok(r) => r, Err(e) => return fail(StatusCode::BAD_GATEWAY, e) };
    if !matches!(parts.uri.path(), "/" | "/index.html") || !r.status().is_success() { return pass(r); }
    let mut html = r.text().await.unwrap_or_default();
    let at = html.rfind("</body>").unwrap_or(html.len());
    html.insert_str(at, ADDON);
    ([(header::CONTENT_TYPE, "text/html; charset=utf-8"), (header::CACHE_CONTROL, "no-store")], html).into_response()
}

async fn service_worker() -> impl IntoResponse {
    ([(header::CONTENT_TYPE, "application/javascript"), (header::CACHE_CONTROL, "no-store")],
     "self.addEventListener('install',()=>self.skipWaiting());self.addEventListener('activate',e=>e.waitUntil(\
      caches.keys().then(ks=>Promise.all(ks.map(k=>caches.delete(k)))).then(()=>self.registration.unregister())\
      .then(()=>self.clients.matchAll()).then(cs=>cs.forEach(c=>c.navigate(c.url)))));")
}

fn local(headers: &HeaderMap, port: u16) -> bool {
    let ok = |h: &str| h == format!("127.0.0.1:{port}") || h == format!("localhost:{port}");
    let get = |k| headers.get(k).map(|v: &axum::http::HeaderValue| v.to_str().unwrap_or(""));
    get(header::HOST).is_some_and(ok) && get(header::ORIGIN).is_none_or(|o| o.strip_prefix("http://").is_some_and(ok))
}

/// This server can run shell commands: refuse other origins (CSRF) and foreign Host names (DNS rebinding).
async fn guard(State(port): State<u16>, req: Request, next: Next) -> Response {
    if local(req.headers(), port) { next.run(req).await } else { fail(StatusCode::FORBIDDEN, "cross-origin request refused") }
}

fn open_db(path: &std::path::Path) -> rusqlite::Result<Connection> {
    let db = Connection::open(path)?;
    db.busy_timeout(std::time::Duration::from_secs(30))?;
    db.execute_batch("PRAGMA journal_mode=WAL; PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, created_at REAL, title TEXT);
        CREATE TABLE IF NOT EXISTS messages (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, role TEXT NOT NULL,
            content TEXT, tool_calls_json TEXT, tool_call_id TEXT, created_at REAL);
        CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(session_id, role, content, content='messages', content_rowid='id');
        CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
            INSERT INTO messages_fts(rowid, session_id, role, content) VALUES (new.id, new.session_id, new.role, coalesce(new.content,''));
        END;
        CREATE TABLE IF NOT EXISTS seen (session_id TEXT, hash TEXT, PRIMARY KEY (session_id, hash)) WITHOUT ROWID;
        CREATE TABLE IF NOT EXISTS prefix_summaries (hash TEXT PRIMARY KEY, summary TEXT NOT NULL, created_at REAL);
        CREATE TABLE IF NOT EXISTS tool_execution_ledger (tool_call_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, tool_name TEXT NOT NULL,
            args_json TEXT NOT NULL, state TEXT NOT NULL, result_text TEXT, updated_at REAL);")?;
    Ok(db)
}

pub async fn serve() -> Result<(), Box<dyn std::error::Error>> {
    for d in ["workspace", "conversations", "tool_outputs", "plugins"] { std::fs::create_dir_all(ws().join(d))?; }
    let port: u16 = std::env::var("PROXY_PORT").ok().and_then(|p| p.parse().ok()).unwrap_or(8080);
    let upstream = std::env::var("LLAMA_UPSTREAM").unwrap_or_else(|_| "http://127.0.0.1:8079".into());
    let qee = crate::qee::Qee::init()?;
    tokio::spawn({ let q = qee.clone(); async move { q.warmup().await; } });
    let app = Arc::new(App { db: Mutex::new(open_db(&ws().join("conversations/conversations.db"))?),
        http: reqwest::Client::builder().no_proxy().build()?, upstream, qee });
    let mut router = Router::new()
        .route("/v1/chat/completions", post(chat)).route("/chat/completions", post(chat))
        .route("/compact", post(compact_now)).route("/search", get(search)).route("/health", get(health))
        .route("/qee/stats", get(qee_stats))
        .route("/mcp", post(http_mcp)).route("/service-worker.js", get(service_worker));
    for p in ["/api/folder", "/api/folder/reset", "/api/folder/pick", "/api/projects", "/api/ctx", "/api/plugins", "/api/plugins/install",
        "/api/plugins/remove", "/sessions", "/ledger/update", "/ledger/check"] {
        router = router.route(p, get(api).post(api));
    }
    let router = router.fallback(forward).with_state(app)
        .layer(DefaultBodyLimit::max(100 << 20)) // the 2 MB default would reject images and long histories
        .layer(middleware::from_fn_with_state(port, guard));
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    println!("[qwen4 proxy] http://127.0.0.1:{port}");
    axum::serve(listener, router).await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn m(r: &str) -> Value { json!({"role": r, "content": r}) }
    #[test]
    fn compaction_keeps_template_valid() {
        let h = [m("user"), m("assistant"), m("tool"), m("assistant"), m("tool"), m("tool"), m("tool")];
        let cut = split_at(&h, 2);
        assert_eq!(role(&h[cut]), "assistant");
        let out = assemble(&[m("system")], "s", &h, cut);
        assert_eq!(out.iter().filter(|x| role(x) == "system").count(), 1);
        assert_eq!(role(&out[1]), "user"); // preserved from the summarized part
    }
    #[test]
    fn blocks_foreign_origins() {
        let mut h = HeaderMap::new();
        h.insert(header::HOST, "127.0.0.1:8080".parse().unwrap());
        assert!(local(&h, 8080));
        h.insert(header::ORIGIN, "https://evil.example".parse().unwrap());
        assert!(!local(&h, 8080));
        h.remove(header::ORIGIN);
        h.insert(header::HOST, "evil.example:8080".parse().unwrap());
        assert!(!local(&h, 8080));
    }
    #[test]
    fn decode_guard_routes_fast_and_thinking() {
        let mut fast = json!({});
        apply_decode_health_guard(&mut fast, &[json!({"role": "user", "content": "fix typo in README"})]);
        assert_eq!(fast["reasoning_budget"], 0);
        assert_eq!(fast["presence_penalty"], 1.5);
        assert_eq!(fast["chat_template_kwargs"]["enable_thinking"], false);

        let mut deep = json!({});
        apply_decode_health_guard(&mut deep, &[json!({"role": "user", "content": "refactor the proxy architecture"})]);
        assert_eq!(deep["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(deep["temperature"], 1.0);
    }
    #[test]
    fn repairs_dropped_opening_tool_call_tag() {
        let mut res = json!({
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": "{\"name\": \"read_file\", \"arguments\": {\"path\": \"src/main.rs\"}}</tool_call>"
                }
            }]
        });
        repair_tool_calls(&mut res);
        assert_eq!(res["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(res["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "read_file");
        assert_eq!(res["choices"][0]["message"]["content"], Value::Null);
    }
}
