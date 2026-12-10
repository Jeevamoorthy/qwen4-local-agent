//! Terminal agent. Tools run in-process (no second MCP server process).
use crate::tools::{self, ws, Res};
use serde_json::{json, Value};
use std::io::Write;

fn input(prompt: &str) -> Option<String> {
    print!("{prompt}");
    std::io::stdout().flush().ok()?;
    let mut s = String::new();
    (std::io::stdin().read_line(&mut s).ok()? > 0).then(|| s.trim().to_string())
}

struct Client { http: reqwest::Client, base: String, sid: String }
impl Client {
    async fn send(&self, r: reqwest::RequestBuilder) -> Res<Value> {
        let r = r.header("X-Session-Id", &self.sid).send().await.map_err(|e| e.to_string())?;
        let status = r.status();
        let text = r.text().await.map_err(|e| e.to_string())?;
        if !status.is_success() { return Err(format!("HTTP {status}: {text}")); }
        serde_json::from_str(&text).map_err(|e| e.to_string())
    }
    async fn get(&self, p: &str) -> Res<Value> { self.send(self.http.get(format!("{}{p}", self.base))).await }
    async fn post(&self, p: &str, b: Value) -> Res<Value> { self.send(self.http.post(format!("{}{p}", self.base)).json(&b)).await }
}

fn new_session() -> (String, Vec<Value>) {
    let mut sys = format!("You are Qwen4 local coding assistant. Use tools when helpful. Workspace root is {}.", tools::active_folder().display());
    let mut files: Vec<_> = std::fs::read_dir(ws().join("project_memory")).into_iter().flatten().flatten()
        .map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "md")).collect();
    files.sort();
    for f in files {
        if let Ok(t) = std::fs::read_to_string(&f) { sys += &format!("\n\n## {}\n{}", f.file_name().unwrap().to_string_lossy(), t.trim()); }
    }
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos();
    (format!("cli-{nanos:x}-{}", std::process::id()), vec![json!({"role": "system", "content": sys})])
}

async fn turn(c: &Client, messages: &mut Vec<Value>, oa_tools: &Value) -> Res<()> {
    loop {
        let res = c.post("/v1/chat/completions", json!({"messages": messages, "tools": oa_tools, "temperature": 0.2})).await?;
        if res["_proxy"]["compacted"] == true { println!("[compacted context in use]"); }
        let msg = res["choices"][0]["message"].clone();
        if !msg.is_object() { return Err(format!("bad response: {res}")); }
        messages.push(msg.clone());
        let calls = msg["tool_calls"].as_array().cloned().unwrap_or_default();
        if calls.is_empty() {
            println!("\nqwen4> {}\n", msg["content"].as_str().unwrap_or(""));
            return Ok(());
        }
        for tc in calls {
            let (id, name) = (tc["id"].as_str().unwrap_or(""), tc["function"]["name"].as_str().unwrap_or(""));
            let record = |state: &str, args: &Value, out: &str| json!({"tool_call_id": id, "session_id": c.sid, "tool_name": name, "args": args, "state": state, "result_text": out});
            let raw = tc["function"]["arguments"].as_str().filter(|s| !s.is_empty()).unwrap_or("{}");
            let prior = c.post("/ledger/check", json!({"tool_call_id": id, "session_id": c.sid})).await?;
            // every call must get a tool reply, or the history becomes invalid
            let out = if prior["entry"]["state"] == "Succeeded" {
                prior["entry"]["result_text"].as_str().unwrap_or("").to_string()
            } else {
                match serde_json::from_str::<Value>(raw) {
                    Ok(mut args) if args.is_object() => {
                        let read_only = matches!(name, "list_files" | "read_file" | "git_status");
                        args["approved"] = false.into(); // only the human may approve, never the model
                        if !read_only { args["approved"] = (input(&format!("[confirm] Run {name}({raw})? [y/N]: ")).is_some_and(|a| a.eq_ignore_ascii_case("y"))).into(); }
                        if !read_only && args["approved"] == false {
                            c.post("/ledger/update", record("Failed", &args, "User denied tool execution.")).await?;
                            "User denied tool execution.".into()
                        } else {
                            c.post("/ledger/update", record("Running", &args, "")).await?;
                            let (state, out) = match tools::call_tool(name, &args).await {
                                Ok(o) => ("Succeeded", o), Err(e) => ("Failed", format!("Error: {e}")),
                            };
                            c.post("/ledger/update", record(state, &args, &out)).await?;
                            out
                        }
                    }
                    _ => format!("Error: arguments are not a JSON object: {raw}"),
                }
            };
            println!("[tool:{name}] -> {}", out.chars().take(180).collect::<String>());
            messages.push(json!({"role": "tool", "tool_call_id": id, "content": out}));
        }
    }
}

pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let oa_tools: Value = tools::tool_list().as_array().unwrap().iter()
        .map(|t| json!({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}})).collect();
    let (sid, mut messages) = new_session();
    let mut c = Client { http: reqwest::Client::builder().no_proxy().build()?, sid,
        base: std::env::var("QWEN4_PROXY_URL").unwrap_or_else(|_| "http://127.0.0.1:8080".into()) };
    println!("Commands: /new | /compact | /search <q> | /sessions | /folder [path] | /plugin <git-url> | /plugins | /stats | /mcp | /exit\n");
    while let Some(line) = input("you> ") {
        let (cmd, arg) = line.split_once(' ').unwrap_or((&line, ""));
        let arg = arg.trim().trim_matches('"');
        if cmd == "/exit" { break; }
        let result: Res<()> = async {
            match cmd {
                "" => {}
                "/new" => { (c.sid, messages) = new_session(); println!("[new conversation]"); }
                "/compact" => {
                    let r = c.post("/compact", json!({"messages": messages, "tools": oa_tools})).await?;
                    messages = r["messages"].as_array().cloned().ok_or("bad compact response")?;
                    println!("[compact] compacted={} | est_tokens={}", r["compacted"], r["tokens"]);
                }
                "/search" => {
                    let url = reqwest::Url::parse_with_params(&format!("{}/search", c.base), [("q", arg)]).map_err(|e| e.to_string())?;
                    for row in c.send(c.http.get(url)).await?["results"].as_array().into_iter().flatten() {
                        println!("  [{} #{} {}] {}", row["session_id"], row["rowid"], row["role"], row["snippet"]);
                    }
                }
                "/sessions" => println!("{:#}", c.get("/sessions").await?),
                "/stats" => println!("{:#}", c.get("/health").await?),
                "/mcp" => println!("{}", tools::tool_list().as_array().unwrap().iter().filter_map(|t| t["name"].as_str()).collect::<Vec<_>>().join(", ")),
                "/folder" if arg.is_empty() => println!("Active folder: {}", tools::active_folder().display()),
                "/folder" => println!("Active folder: {}", tools::set_folder(arg)?),
                "/plugins" => for p in tools::registry() { println!("  {} | {}", p["name"], p["url"]); },
                "/plugin" if !arg.is_empty() => {
                    if input(&format!("[confirm] Clone & install {arg}? [y/N]: ")).is_some_and(|a| a.eq_ignore_ascii_case("y")) {
                        println!("{:#}", tools::install_plugin(arg, true).await?);
                    }
                }
                _ => {
                    let before = messages.len();
                    messages.push(json!({"role": "user", "content": line}));
                    if let Err(e) = turn(&c, &mut messages, &oa_tools).await {
                        if messages.len() == before + 1 { messages.pop(); }
                        return Err(e);
                    }
                }
            }
            Ok(())
        }.await;
        if let Err(e) = result { println!("[error] {e}"); }
    }
    Ok(())
}
