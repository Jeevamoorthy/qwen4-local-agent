mod cli;
mod proxy;
mod qee;
mod tools;

// `worker_threads` was previously hard-pinned to 2, which caps the proxy to 2 OS threads for
// SQLite transactions, SHA-256 hashing, and concurrent upstream/tool-call I/O no matter how many
// cores the host has. Letting Tokio default to the host's logical core count costs nothing when
// idle and removes that artificial ceiling under concurrent load.
#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    match std::env::args().nth(1).as_deref() {
        Some("proxy") => proxy::serve().await,
        Some("mcp") => tools::stdio().await,
        Some("cli") => cli::run().await,
        _ => Err("usage: qwen4 <proxy|mcp|cli>".into()),
    }
}
