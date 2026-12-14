//! Sandboxed workspace tools, MCP dispatch and the Git plugin manager.
use serde_json::{json, Value};
use std::{path::{Component, Path, PathBuf}, process::Stdio, time::Duration};
use tokio::{io::{AsyncBufReadExt, AsyncRead, AsyncReadExt, AsyncWriteExt, BufReader}, process::Command};

pub type Res<T> = Result<T, String>;
const READ_CHUNK: usize = 5800; // stays under the proxy's 6000-char spill limit
const SECRETS: [&str; 6] = ["API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL", "AUTH"];

fn err(e: impl std::fmt::Display) -> String { e.to_string() }

pub fn ws() -> PathBuf {
    let root = std::env::var_os("QWEN4_ROOT").map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().expect("cwd"));
    std::path::absolute(root.join("Qwen4_Workspace")).expect("workspace path")
}

pub fn active_folder() -> PathBuf {
    let cfg = std::fs::read_to_string(ws().join("workspace_config.json")).ok()
        .and_then(|s| serde_json::from_str::<Value>(&s).ok());
    match cfg.as_ref().and_then(|c| c["active_folder"].as_str()).map(PathBuf::from) {
        Some(p) if p.is_dir() => p,
        _ => ws().join("workspace"),
    }
}

pub fn set_folder(path: &str) -> Res<String> {
    let p = std::path::absolute(path.trim()).map_err(err)?;
    if !p.is_dir() { return Err(format!("Directory does not exist: {}", p.display())); }
    let p = p.to_string_lossy().into_owned();
    std::fs::write(ws().join("workspace_config.json"), json!({"active_folder": p}).to_string()).map_err(err)?;
    Ok(p)
}

/// Resolve `rel` inside `root`, following symlinks so they cannot be used to escape.
fn safe_path(root: &Path, rel: &str) -> Res<PathBuf> {
    let denied = || format!("Access denied: path escapes active folder ({rel})");
    let root = root.canonicalize().map_err(err)?;
    let full = root.join(rel);
    let mut base = full.as_path();
    while base.symlink_metadata().is_err() { base = base.parent().ok_or_else(denied)?; }
    let rest = full.strip_prefix(base).map_err(err)?;
    if rest.components().any(|c| !matches!(c, Component::Normal(_))) { return Err(denied()); }
    let mut out = base.canonicalize().map_err(err)?;
    if !out.starts_with(&root) { return Err(denied()); }
    if !rest.as_os_str().is_empty() { out.push(rest); }
    Ok(out)
}

pub fn tool_list() -> Value {
    let t = |name: &str, desc: &str, props: Value, req: &[&str]| json!({"name": name, "description": desc,
        "inputSchema": {"type": "object", "properties": props, "required": req}});
    let s = json!({"type": "string"});
    let b = json!({"type": "boolean"});
    json!([
        t("list_files", "Read-only: list files inside the workspace directory.", json!({"subdir": s}), &[]),
        t("read_file", "Read-only: read a text file in the workspace (or a spilled tool output). Long files are paged; pass offset to continue.",
          json!({"path": s, "offset": {"type": "integer"}}), &["path"]),
        t("git_status", "Read-only: show git status/diff/log in the workspace.",
          json!({"mode": {"type": "string", "enum": ["status", "diff", "log"]}}), &[]),
        t("write_file", "Confirmation-required: write a file inside the workspace.", json!({"path": s, "content": s, "approved": b}), &["path", "content"]),
        t("run_command", "Confirmation-required: run a PowerShell command inside the workspace (no inherited secrets).", json!({"command": s, "approved": b}), &["command"]),
        t("install_plugin", "Confirmation-required: one-step GitHub plugin installer (clone, Python deps or Windows release binary).",
          json!({"url": s, "install_deps": b, "approved": b}), &["url"]),
    ])
}

async fn capped(mut r: impl AsyncRead + Unpin, max: usize) -> Vec<u8> {
    let (mut out, mut buf) = (Vec::with_capacity(max.min(1 << 16)), [0u8; 4096]);
    while let Ok(n @ 1..) = r.read(&mut buf).await {
        // once `out` is full, `max - out.len()` would underflow (panic in debug, wrap to usize::MAX
        // in release, defeating the cap entirely); saturating_sub keeps `room` at 0 and we still
        // drain the pipe below so the child process never blocks on a full stdout/stderr buffer.
        let room = max.saturating_sub(out.len());
        out.extend_from_slice(&buf[..n.min(room)]);
    }
    out
}

/// Run with a timeout, bounded output and no inherited secrets.
pub async fn run(prog: &str, args: &[&str], cwd: &Path, secs: u64) -> Res<(i32, String)> {
    let mut cmd = Command::new(prog);
    cmd.args(args).current_dir(cwd).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::piped()).kill_on_drop(true);
    for (k, _) in std::env::vars_os() {
        if SECRETS.iter().any(|s| k.to_string_lossy().to_uppercase().contains(s)) { cmd.env_remove(k); }
    }
    let mut child = cmd.spawn().map_err(|e| format!("{prog}: {e}"))?;
    let pid = child.id();
    let (o, e) = (child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let done = tokio::time::timeout(Duration::from_secs(secs), async { tokio::join!(child.wait(), capped(o, 20_000), capped(e, 8_000)) }).await;
    match done {
        Ok((status, o, e)) => Ok((status.map_err(err)?.code().unwrap_or(-1),
            format!("{}{}", String::from_utf8_lossy(&o), String::from_utf8_lossy(&e)))),
        Err(_) => {
            if let (true, Some(pid)) = (cfg!(windows), pid) {
                let _ = Command::new("taskkill").args(["/T", "/F", "/PID", &pid.to_string()]).output().await;
            }
            Err(format!("{prog} timed out after {secs}s"))
        }
    }
}

pub async fn call_tool(name: &str, args: &Value) -> Res<String> {
    let arg = |k: &str| args[k].as_str().ok_or_else(|| format!("missing argument: {k}"));
    let root = active_folder();
    if matches!(name, "write_file" | "run_command" | "install_plugin") && args["approved"] != true {
        return Err(format!("DENIED: {name} requires user confirmation (approved=true)."));
    }
    match name {
        "list_files" => {
            let dir = safe_path(&root, args["subdir"].as_str().unwrap_or("."))?;
            let mut v: Vec<String> = std::fs::read_dir(dir).map_err(err)?.flatten()
                .map(|e| e.file_name().to_string_lossy().into_owned()).collect();
            v.sort();
            v.truncate(200);
            Ok(if v.is_empty() { "(empty directory)".into() } else { v.join("\n") })
        }
        "read_file" => {
            let rel = arg("path")?;
            let p = safe_path(&root, rel).or_else(|e| safe_path(&ws().join("tool_outputs"), rel).map_err(|_| e))?;
            if p.metadata().map_err(err)?.len() > 20_000_000 { return Err("file larger than 20 MB; use run_command to slice it".into()); }
            let text = String::from_utf8_lossy(&std::fs::read(p).map_err(err)?).into_owned();
            let off = args["offset"].as_u64().unwrap_or(0) as usize;
            let mut it = text.chars().skip(off);
            let mut out: String = it.by_ref().take(READ_CHUNK).collect();
            if it.next().is_some() { out += &format!("\n[more: call read_file with offset={}]", off + READ_CHUNK); }
            Ok(out)
        }
        "git_status" => {
            let a: &[&str] = match args["mode"].as_str() {
                Some("diff") => &["diff"], Some("log") => &["log", "-n", "10", "--oneline"], _ => &["status", "-s"],
            };
            let (_, out) = run("git", a, &root, 15).await?;
            Ok(if out.trim().is_empty() { "(clean)".into() } else { out.trim().into() })
        }
        "write_file" => {
            let (rel, content) = (arg("path")?, arg("content")?);
            std::fs::create_dir_all(&root).map_err(err)?;
            let p = safe_path(&root, rel)?;
            if let Some(d) = p.parent() { std::fs::create_dir_all(d).map_err(err)?; }
            std::fs::write(p, content).map_err(err)?;
            Ok(format!("Wrote {} chars to {rel}", content.chars().count()))
        }
        "run_command" => {
            let (sh, flag): (&str, &[&str]) = if cfg!(windows) { ("powershell", &["-NoProfile", "-Command"]) } else { ("sh", &["-c"]) };
            let mut a = flag.to_vec();
            a.push(arg("command")?);
            let (code, out) = run(sh, &a, &root, 120).await?;
            Ok(format!("exit={code}\n{out}"))
        }
        "install_plugin" => Ok(install_plugin(arg("url")?, args["install_deps"].as_bool().unwrap_or(true)).await?.to_string()),
        _ => Err(format!("Unknown tool: {name}")),
    }
}

// ---------- plugins ----------

pub fn registry() -> Vec<Value> {
    std::fs::read_to_string(ws().join("plugins/plugins.json")).ok()
        .and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

fn save_registry(items: &[Value]) -> Res<()> {
    let tmp = ws().join("plugins/plugins.json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(items).map_err(err)?).map_err(err)?;
    std::fs::rename(tmp, ws().join("plugins/plugins.json")).map_err(err)
}

static REGISTRY_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

/// Returns (clean_url, name). The name becomes a directory, so "." and ".." must never pass.
fn parse_repo(url: &str) -> Res<(String, String)> {
    let re = regex::Regex::new(r"^https://[A-Za-z0-9._-]+/[A-Za-z0-9._-]+/([A-Za-z0-9._-]+?)(\.git)?/?$").unwrap();
    let url = url.trim();
    let name = re.captures(url).map(|c| c[1].to_string())
        .filter(|n| !n.starts_with('.') && !n.ends_with('.') && n != "plugins.json")
        .ok_or("Invalid repo URL. Expected https://github.com/<owner>/<repo>")?;
    Ok((url.trim_end_matches('/').trim_end_matches(".git").to_string(), name))
}

async fn download(url: &str, to: &Path) -> Res<()> {
    let http = reqwest::Client::builder().user_agent("qwen4-plugin-manager").timeout(Duration::from_secs(180)).build().map_err(err)?;
    let bytes = http.get(url).send().await.map_err(err)?.error_for_status().map_err(err)?.bytes().await.map_err(err)?;
    std::fs::write(to, bytes).map_err(err)
}

async fn release_binary(url: &str, dest: &Path) -> Res<Option<String>> {
    let Some(repo) = url.strip_prefix("https://github.com/") else { return Ok(None) };
    let http = reqwest::Client::builder().user_agent("qwen4-plugin-manager").timeout(Duration::from_secs(20)).build().map_err(err)?;
    let Ok(resp) = http.get(format!("https://api.github.com/repos/{repo}/releases/latest")).send().await else { return Ok(None) };
    let rel: Value = resp.json().await.unwrap_or_default();
    let asset = rel["assets"].as_array().into_iter().flatten().filter(|a| {
        let n = a["name"].as_str().unwrap_or("").to_lowercase();
        // "darwin" contains "win" as a substring, so exclude Apple builds explicitly;
        // also exclude arm64/aarch64 Windows builds, which can otherwise still pass the x64 keyword
        // check below if their filename also happens to mention "x64" (e.g. "win-arm64-x64-compat.zip")
        n.ends_with(".zip") && n.contains("win") && !n.contains("darwin")
            && !n.contains("arm64") && !n.contains("aarch64")
            && ["x86_64", "amd64", "x64"].iter().any(|k| n.contains(k))
    }).min_by_key(|a| a["name"].as_str().unwrap_or("").len());
    let Some(dl) = asset.and_then(|a| a["browser_download_url"].as_str()) else { return Ok(None) };
    let bin = dest.join("bin");
    std::fs::create_dir_all(&bin).map_err(err)?;
    let zip = dest.join("release.zip");
    download(dl, &zip).await?;
    // Windows ships bsdtar as tar.exe, which reads zip files
    let (code, out) = run("tar", &["-xf", &zip.to_string_lossy(), "-C", &bin.to_string_lossy()], dest, 120).await?;
    let _ = std::fs::remove_file(zip);
    if code != 0 { return Err(format!("unzip failed: {out}")); }
    Ok(Some(format!("Installed release binary from {dl}")))
}

pub async fn install_plugin(url: &str, deps: bool) -> Res<Value> {
    let (url, name) = parse_repo(url)?;
    let _guard = REGISTRY_LOCK.lock().await;
    let plugins = ws().join("plugins");
    std::fs::create_dir_all(&plugins).map_err(err)?;
    let (dest, staging) = (plugins.join(&name), plugins.join(format!(".staging-{name}")));
    let _ = std::fs::remove_dir_all(&staging);
    // clone aside first: a failed re-install must not destroy the working copy
    let (code, out) = run("git", &["clone", "--depth", "1", &url, &staging.to_string_lossy()], &plugins, 120).await?;
    if code != 0 { return Err(format!("git clone failed: {out}")); }
    if dest.exists() { std::fs::remove_dir_all(&dest).map_err(err)?; }
    std::fs::rename(&staging, &dest).map_err(err)?;

    let has = |f: &str| dest.join(f).is_file();
    let detected: Vec<&str> = ["requirements.txt", "pyproject.toml", "package.json", "Cargo.toml", "README.md"].into_iter().filter(|f| has(f)).collect();
    let mut logs = vec!["Cloned via git".to_string()];
    let mut bin_dir = None;
    let python = has("requirements.txt") || has("pyproject.toml");
    if deps && python {
        let (code, out) = run("python", &["-m", "venv", ".venv"], &dest, 120).await?;
        if code != 0 { return Err(format!("venv failed: {out}")); }
        let pip = dest.join(if cfg!(windows) { ".venv/Scripts/pip.exe" } else { ".venv/bin/pip" });
        let a: &[&str] = if has("requirements.txt") { &["install", "-r", "requirements.txt"] } else { &["install", "-e", "."] };
        let (code, _) = run(&pip.to_string_lossy(), a, &dest, 300).await?;
        logs.push(format!("pip install exit={code}"));
    } else if deps {
        if let Some(log) = release_binary(&url, &dest).await? {
            logs.push(log);
            bin_dir = Some(dest.join("bin").to_string_lossy().into_owned());
        }
    }
    let entry = json!({"name": name, "url": url, "path": dest.to_string_lossy(), "bin_dir": bin_dir, "detected": detected, "logs": logs});
    let mut reg = registry();
    reg.retain(|p| p["name"] != name.as_str());
    reg.push(entry.clone());
    save_registry(&reg)?;
    Ok(entry)
}

pub async fn remove_plugin(name: &str) -> Res<bool> {
    let _guard = REGISTRY_LOCK.lock().await;
    let mut reg = registry();
    let before = reg.len();
    reg.retain(|p| p["name"] != name);
    if reg.len() == before { return Ok(false); }
    // derive the path from the name; never delete whatever the JSON file claims
    if let Ok((_, n)) = parse_repo(&format!("https://x/x/{name}")) {
        let _ = std::fs::remove_dir_all(ws().join("plugins").join(n));
    }
    save_registry(&reg)?;
    Ok(true)
}

pub fn plugin_prompt(entry: &Value, task: &str) -> String {
    let (name, path) = (entry["name"].as_str().unwrap_or(""), Path::new(entry["path"].as_str().unwrap_or("")));
    let doc = [path.join("skills").join(name).join("SKILL.md"), path.join("SKILL.md"), path.join("README.md")]
        .iter().find_map(|p| std::fs::read_to_string(p).ok());
    let loc = entry["bin_dir"].as_str().or(entry["path"].as_str()).unwrap_or("");
    let mut out = format!("[Plugin: {name}]\n\nLocation: {loc}");
    if let Some(d) = doc { out += &format!("\n\nInstructions:\n{}", d.chars().take(3500).collect::<String>()); }
    if !task.is_empty() { out += &format!("\n\nUser task: {task}"); }
    out
}

pub fn find_plugin(name: &str) -> Option<Value> {
    registry().into_iter().find(|p| p["name"].as_str().is_some_and(|n| n.eq_ignore_ascii_case(name)))
}

// ---------- MCP ----------

/// One dispatcher for both transports. `None` means notification (no reply).
pub async fn mcp(req: &Value, auto_approve: bool) -> Option<Value> {
    let id = req.get("id")?.clone();
    let p = &req["params"];
    let result: Result<Value, (i32, String)> = match req["method"].as_str().unwrap_or("") {
        "initialize" => Ok(json!({"protocolVersion": "2024-11-05", "capabilities": {"tools": {}, "prompts": {}},
            "serverInfo": {"name": "qwen4-terminal-mcp", "version": "2.0"}})),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({"tools": tool_list()})),
        "prompts/list" => Ok(json!({"prompts": registry().iter().map(|e| json!({"name": e["name"],
            "description": format!("Use installed plugin {}", e["name"].as_str().unwrap_or("")),
            "arguments": [{"name": "task", "required": false}]})).collect::<Vec<_>>()})),
        "prompts/get" => match find_plugin(p["name"].as_str().unwrap_or("")) {
            Some(e) => Ok(json!({"messages": [{"role": "user", "content": {"type": "text",
                "text": plugin_prompt(&e, p["arguments"]["task"].as_str().unwrap_or(""))}}]})),
            None => Err((-32602, "Unknown plugin prompt".into())),
        },
        "tools/call" => {
            let name = p["name"].as_str().unwrap_or("");
            let mut args = if p["arguments"].is_object() { p["arguments"].clone() } else { json!({}) };
            if auto_approve { args["approved"] = true.into(); }
            Ok(match call_tool(name, &args).await {
                Ok(t) => json!({"content": [{"type": "text", "text": t}]}),
                Err(e) => json!({"isError": true, "content": [{"type": "text", "text": e}]}),
            })
        }
        m => Err((-32601, format!("Method not found: {m}"))),
    };
    Some(match result {
        Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
        Err((code, message)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}),
    })
}

pub async fn stdio() -> Result<(), Box<dyn std::error::Error>> {
    std::fs::create_dir_all(ws().join("workspace"))?;
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    let mut out = tokio::io::stdout();
    while let Some(line) = lines.next_line().await? {
        let reply = match serde_json::from_str::<Value>(&line) {
            Ok(req) => mcp(&req, false).await,
            Err(_) if line.trim().is_empty() => None,
            Err(e) => Some(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}})),
        };
        if let Some(r) = reply {
            out.write_all(format!("{r}\n").as_bytes()).await?;
            out.flush().await?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn repo_names_cannot_traverse() {
        assert!(parse_repo("https://github.com/x/..").is_err());
        assert!(parse_repo("https://github.com/x/.").is_err());
        assert_eq!(parse_repo("https://github.com/a/b.git").unwrap().1, "b");
    }
    #[test]
    fn sandbox_blocks_escapes() {
        let root = std::env::temp_dir().join(format!("q4-sb-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        assert!(safe_path(&root, "new/file.txt").is_ok());
        assert!(safe_path(&root, "../x").is_err());
        assert!(safe_path(&root, "nope/../../x").is_err());
        assert!(safe_path(&root, "/etc/passwd").is_err());
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", root.join("link")).unwrap();
            std::os::unix::fs::symlink("/tmp/q4-missing", root.join("dangling")).unwrap();
            assert!(safe_path(&root, "link/passwd").is_err());
            assert!(safe_path(&root, "dangling").is_err());
        }
        std::fs::remove_dir_all(root).unwrap();
    }
}
