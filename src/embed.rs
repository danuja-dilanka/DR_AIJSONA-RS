//! Embedding and LLM clients. The production implementation talks to Ollama over HTTP.
//! Tests substitute their own implementations of the same traits.

use anyhow::{Context, Result, anyhow};
use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>>;
}

#[async_trait]
pub trait Llm: Send + Sync {
    async fn generate(&self, prompt: &str) -> Result<String>;
}

pub struct OllamaClient {
    http: reqwest::Client,
    base_url: String,
    embed_model: String,
    chat_model: String,
}

#[derive(Deserialize)]
struct EmbedResponse {
    embeddings: Vec<Vec<f32>>,
}

#[derive(Deserialize)]
struct GenerateResponse {
    response: String,
}

impl OllamaClient {
    pub fn new(base_url: &str, embed_model: &str, chat_model: &str) -> Self {
        OllamaClient {
            http: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_owned(),
            embed_model: embed_model.to_owned(),
            chat_model: chat_model.to_owned(),
        }
    }
}

#[async_trait]
impl Embedder for OllamaClient {
    /// Batches inputs through Ollama's /api/embed endpoint.
    async fn embed(&self, texts: &[String]) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(texts.len());
        for batch in texts.chunks(64) {
            let resp: EmbedResponse = self
                .http
                .post(format!("{}/api/embed", self.base_url))
                .json(&json!({ "model": self.embed_model, "input": batch }))
                .send()
                .await
                .context("embedding request failed")?
                .error_for_status()
                .context("embedding server returned an error")?
                .json()
                .await
                .context("invalid embedding response")?;
            if resp.embeddings.len() != batch.len() {
                return Err(anyhow!("embedding count mismatch"));
            }
            out.extend(resp.embeddings);
        }
        Ok(out)
    }
}

#[async_trait]
impl Llm for OllamaClient {
    async fn generate(&self, prompt: &str) -> Result<String> {
        let resp: GenerateResponse = self
            .http
            .post(format!("{}/api/generate", self.base_url))
            .json(&json!({
                "model": self.chat_model,
                "prompt": prompt,
                "stream": false,
                "options": { "temperature": 0 }
            }))
            .send()
            .await
            .context("LLM request failed")?
            .error_for_status()
            .context("LLM server returned an error")?
            .json()
            .await
            .context("invalid LLM response")?;
        Ok(resp.response)
    }
}
