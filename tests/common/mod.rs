//! Shared test harness: fixture copy, fake embedder and LLM, app construction, HTTP helpers.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use axum::{body::Body, http::Request, Router};
use http_body_util::BodyExt;
use jsonwebtoken::{encode, EncodingKey, Header};
use serde_json::{json, Value};
use tower::ServiceExt;

use dr_aijsona::{
    brain::Brain, cache::ExactCache, config::Config, embed::{Embedder, Llm},
    loader::{tokenize, Loader}, router, semantic::SemanticCache, AppState,
};

pub const SECRET: &str = "test-secret-that-is-long-enough-for-hs256-ok";

/// Bag-of-words hashing embedding: deterministic, no model needed.
pub struct HashEmbedder;

#[async_trait]
impl Embedder for HashEmbedder {
    async fn embed(&self, texts: &[String]) -> anyhow::Result<Vec<Vec<f32>>> {
        Ok(texts
            .iter()
            .map(|t| {
                let mut v = vec![0f32; 256];
                for tok in tokenize(t) {
                    let h = tok.bytes().fold(7u64, |acc, b| acc.wrapping_mul(31).wrapping_add(b as u64));
                    v[(h % 256) as usize] += 1.0;
                }
                v
            })
            .collect())
    }
}

/// Echoes the context the model received, so tests can see what reached the LLM.
pub struct EchoLlm;

#[async_trait]
impl Llm for EchoLlm {
    async fn generate(&self, prompt: &str) -> anyhow::Result<String> {
        let ctx = prompt
            .split("Context:\n")
            .nth(1)
            .and_then(|s| s.split("\n\nQuestion: ").next())
            .unwrap_or("");
        Ok(format!("LLM_CONTEXT<<{}>>", ctx.replace("\n\n", " || ")))
    }
}

pub struct Env {
    pub dir: PathBuf,
    pub state: Arc<AppState>,
    pub app: Router,
}

fn copy_dir(src: &Path, dst: &Path) {
    fs::create_dir_all(dst).unwrap();
    for entry in fs::read_dir(src).unwrap() {
        let entry = entry.unwrap();
        let target = dst.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

pub fn setup(semantic_threshold: f32) -> Env {
    let dir = std::env::temp_dir().join(format!("dr_aijsona_test_{}", uuid::Uuid::new_v4().simple()));
    let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    copy_dir(&fixtures.join("data"), &dir.join("data"));
    copy_dir(&fixtures.join("schemas"), &dir.join("schemas"));
    fs::copy(fixtures.join("policy.json"), dir.join("policy.json")).unwrap();

    let cfg = Config {
        ollama_base_url: "fake".into(),
        chat_model: "fake-llm".into(),
        embed_model: "fake-embed".into(),
        jwt_secret: SECRET.into(),
        data_path: dir.join("data"),
        schema_path: dir.join("schemas"),
        policy_file: dir.join("policy.json"),
        faiss_base_path: dir.join("faiss"),
        semantic_cache_path: dir.join("semantic"),
        retrieval_k: 10,
        context_top_n: 3,
        semantic_threshold,
        exact_cache_ttl: Duration::from_secs(1200),
        title: "test".into(),
    };
    let embedder: Arc<dyn Embedder> = Arc::new(HashEmbedder);
    let llm: Arc<dyn Llm> = Arc::new(EchoLlm);
    let loader = Loader::new(&cfg.data_path, &cfg.schema_path, &cfg.policy_file);
    let brain = Arc::new(Brain::new(cfg.faiss_base_path.clone(), cfg.policy_file.clone(), loader, embedder.clone()));
    let semantic = SemanticCache::new(cfg.semantic_cache_path.clone(), embedder.clone(), cfg.semantic_threshold);
    let exact = ExactCache::new(cfg.exact_cache_ttl);
    let state = Arc::new(AppState { cfg, brain, semantic, exact, embedder, llm });
    let app = router(state.clone());
    Env { dir, state, app }
}

pub fn token(role: &str) -> String {
    let claims = json!({ "role": role });
    format!("Bearer {}", encode(&Header::default(), &claims, &EncodingKey::from_secret(SECRET.as_bytes())).unwrap())
}

pub async fn request(app: &Router, method: &str, uri: &str, role: &str, body: Option<Value>) -> (u16, Value) {
    let mut builder = Request::builder().method(method).uri(uri).header("authorization", token(role));
    let body = match body {
        Some(b) => {
            builder = builder.header("content-type", "application/json");
            Body::from(b.to_string())
        }
        None => Body::empty(),
    };
    let resp = app.clone().oneshot(builder.body(body).unwrap()).await.unwrap();
    let status = resp.status().as_u16();
    let bytes = resp.into_body().collect().await.unwrap().to_bytes();
    (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
}

pub async fn ask(env: &Env, role: &str, question: &str) -> Value {
    let (status, body) = request(&env.app, "POST", "/ask", role, Some(json!({ "question": question }))).await;
    assert_eq!(status, 200, "ask failed: {body}");
    body
}

/// Background cache writes happen after the response. Give them a moment.
pub async fn settle() {
    tokio::time::sleep(Duration::from_millis(100)).await;
}

/// Trigger a rebuild through the endpoint and wait until the new generation is live.
pub async fn retrain(env: &Env) {
    let before = env.state.brain.active_version().await.unwrap();
    let (status, _) = request(&env.app, "POST", "/retrain", "admin", None).await;
    assert_eq!(status, 200);
    for _ in 0..200 {
        if env.state.brain.active_version().await.unwrap() != before {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    settle().await;
}

pub fn write_json(path: &Path, value: &Value) {
    fs::write(path, value.to_string()).unwrap();
}

pub fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).unwrap()).unwrap()
}
