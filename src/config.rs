//! Settings from environment variables. Same names as the Python version.

use std::env;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};

#[derive(Debug, Clone)]
pub struct Config {
    pub ollama_base_url: String,
    pub chat_model: String,
    pub embed_model: String,
    pub jwt_secret: String,
    pub data_path: PathBuf,
    pub schema_path: PathBuf,
    pub policy_file: PathBuf,
    pub faiss_base_path: PathBuf,
    pub semantic_cache_path: PathBuf,
    pub retrieval_k: usize,
    pub context_top_n: usize,
    pub semantic_threshold: f32,
    pub exact_cache_ttl: Duration,
    pub title: String,
}

fn required(name: &str) -> Result<String> {
    env::var(name).with_context(|| format!("{name} must be set"))
}

fn optional(name: &str, default: &str) -> String {
    env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn parsed<T: std::str::FromStr>(name: &str, default: T) -> Result<T>
where
    T::Err: std::error::Error + Send + Sync + 'static,
{
    match env::var(name) {
        Ok(v) => v.parse().with_context(|| format!("{name} is not a valid value")),
        Err(_) => Ok(default),
    }
}

impl Config {
    pub fn from_env() -> Result<Self> {
        let jwt_secret = required("JWT_SECRET")?;
        if jwt_secret.is_empty() {
            anyhow::bail!("JWT_SECRET must not be empty");
        }
        Ok(Config {
            ollama_base_url: required("OLLAMA_BASE_URL")?,
            chat_model: required("OLLAMAMODEL")?,
            embed_model: required("OLLAMAEMBEDMODEL")?,
            jwt_secret,
            data_path: optional("DATA_PATH", "./data").into(),
            schema_path: optional("SCHEMA_PATH", "./schemas").into(),
            policy_file: optional("POLICY_FILE", "./policy.json").into(),
            faiss_base_path: optional("FAISS_BASE_PATH", "./faiss_indexes").into(),
            semantic_cache_path: optional("SEMANTIC_CACHE_PATH", "./semantic_cache_data").into(),
            retrieval_k: parsed("RETRIEVAL_K", 10)?,
            context_top_n: parsed("CONTEXT_TOP_N", 3)?,
            semantic_threshold: parsed("SEMANTIC_THRESHOLD", 0.98)?,
            exact_cache_ttl: Duration::from_secs(parsed("EXACT_CACHE_TTL", 1200)?),
            title: optional("TITLE", "DR_AIJSONA - Enterprise Edition"),
        })
    }
}
