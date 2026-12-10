mod cli;
mod proxy;
mod tools;

#[tokio::main(worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    match std::env::args().nth(1).as_deref() {
        Some("proxy") => proxy::serve().await,
        Some("mcp") => tools::stdio().await,
        Some("cli") => cli::run().await,
        _ => Err("usage: qwen4 <proxy|mcp|cli>".into()),
    }
}
