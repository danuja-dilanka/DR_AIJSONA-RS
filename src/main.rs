use std::sync::Arc;

use dr_aijsona::{
    brain::Brain, cache::ExactCache, config::Config, embed::{Embedder, Llm, OllamaClient},
    loader::Loader, router, semantic::SemanticCache, AppState,
};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    dotenvy::dotenv().ok();
    let cfg = Config::from_env()?;

    let client = Arc::new(OllamaClient::new(&cfg.ollama_base_url, &cfg.embed_model, &cfg.chat_model));
    let embedder: Arc<dyn Embedder> = client.clone();
    let llm: Arc<dyn Llm> = client;

    let loader = Loader::new(&cfg.data_path, &cfg.schema_path, &cfg.policy_file);
    let brain = Arc::new(Brain::new(cfg.faiss_base_path.clone(), cfg.policy_file.clone(), loader, embedder.clone()));
    let semantic = SemanticCache::new(cfg.semantic_cache_path.clone(), embedder.clone(), cfg.semantic_threshold);
    let exact = ExactCache::new(cfg.exact_cache_ttl);

    let bind = std::env::var("BIND_ADDR").unwrap_or_else(|_| "0.0.0.0:8000".into());
    let state = Arc::new(AppState { cfg, brain, semantic, exact, embedder, llm });
    println!("[server] listening on {bind}");
    let listener = tokio::net::TcpListener::bind(&bind).await?;
    axum::serve(listener, router(state)).await?;
    Ok(())
}
