//! HTTP endpoints: POST /ask, POST /retrain, GET /health.

use std::collections::HashSet;
use std::sync::Arc;

use axum::{
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
    routing::{get, post},
    Json, Router,
};
use jsonwebtoken::{decode, Algorithm, DecodingKey, Validation};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::brain::Brain;
use crate::cache::ExactCache;
use crate::config::Config;
use crate::embed::{Embedder, Llm};
use crate::rerank::rerank;
use crate::semantic::SemanticCache;

const RAG_TEMPLATE: &str = "You are a professional business assistant. Answer directly using only the context below.
Rules: never mention JSON, databases, or \"provided data\". Keep responses conversational and concise.

Context:
{context}

Question: {question}
Answer:";

pub struct AppState {
    pub cfg: Config,
    pub brain: Arc<Brain>,
    pub semantic: SemanticCache,
    pub exact: ExactCache,
    pub embedder: Arc<dyn Embedder>,
    pub llm: Arc<dyn Llm>,
}

pub fn router(state: Arc<AppState>) -> Router {
    Router::new()
        .route("/ask", post(ask))
        .route("/retrain", post(retrain))
        .route("/health", get(health))
        .with_state(state)
}

/// Error shaped like FastAPI's `{"detail": ...}`.
pub struct ApiError(StatusCode, String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(json!({ "detail": self.1 }))).into_response()
    }
}

fn internal(e: impl std::fmt::Display) -> ApiError {
    ApiError(StatusCode::INTERNAL_SERVER_ERROR, format!("Engine error: {e}"))
}

fn role_from_headers(headers: &HeaderMap, secret: &str) -> Result<String, ApiError> {
    let unauthorized = |msg: &str| ApiError(StatusCode::UNAUTHORIZED, msg.to_owned());
    let header = headers
        .get("authorization")
        .and_then(|v| v.to_str().ok())
        .filter(|v| v.starts_with("Bearer "))
        .ok_or_else(|| unauthorized("Unauthorized"))?;
    let token = header.trim_start_matches("Bearer ");
    // Match PyJWT: `exp` is checked when present but not required.
    let mut validation = Validation::new(Algorithm::HS256);
    validation.required_spec_claims = HashSet::new();
    let claims = decode::<Value>(token, &DecodingKey::from_secret(secret.as_bytes()), &validation)
        .map_err(|_| unauthorized("Invalid or expired session"))?
        .claims;
    claims
        .get("role")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| unauthorized("Token missing 'role' claim"))
}

#[derive(Deserialize)]
pub struct QueryRequest {
    question: String,
}

async fn answer_from_engine(state: &AppState, question: &str, role: &str) -> anyhow::Result<String> {
    let Some(index) = state.brain.get_retriever(role).await? else {
        return Ok("I don't have access to information for your role.".into());
    };
    let query = state.embedder.embed(&[question.to_owned()]).await?;
    let Some(query) = query.first() else {
        return Ok("I couldn't find any relevant details in the available records.".into());
    };
    let candidates: Vec<String> = index
        .search(query, state.cfg.retrieval_k)
        .into_iter()
        .map(|(_, text)| text.clone())
        .collect();
    if candidates.is_empty() {
        return Ok("I couldn't find any relevant details in the available records.".into());
    }
    let order = rerank(question, &candidates);
    let context = order
        .iter()
        .take(state.cfg.context_top_n)
        .map(|&i| candidates[i].as_str())
        .collect::<Vec<_>>()
        .join("\n\n");
    let prompt = RAG_TEMPLATE.replace("{context}", &context).replace("{question}", question);
    state.llm.generate(&prompt).await
}

async fn ask(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Json(req): Json<QueryRequest>,
) -> Result<Json<Value>, ApiError> {
    let role = role_from_headers(&headers, &state.cfg.jwt_secret)?;
    let question = req.question.trim().to_owned();
    if question.is_empty() {
        return Err(ApiError(StatusCode::UNPROCESSABLE_ENTITY, "Question must not be empty.".into()));
    }

    let version = state.brain.active_version().await.map_err(internal)?;
    let normalized = question.to_lowercase().split_whitespace().collect::<Vec<_>>().join(" ");
    let cache_key = format!("{version}:{role}:{normalized}");

    if let Some(answer) = state.exact.get(&cache_key) {
        return Ok(Json(json!({ "answer": answer, "source": "exact_cache" })));
    }

    let signature = state.brain.entity_signature(&question).await.map_err(internal)?;
    match state.semantic.check(&question, &signature, &role, &version).await {
        Ok(Some(answer)) => return Ok(Json(json!({ "answer": answer, "source": "semantic_cache" }))),
        Ok(None) => {}
        Err(e) => println!("[warn] Semantic cache lookup failed: {e}"),
    }

    let answer = answer_from_engine(&state, &question, &role).await.map_err(internal)?;

    // Populate caches in the background, as the Python version does.
    let bg = state.clone();
    let (a, q, sig, r, v) = (answer.clone(), question.clone(), signature.clone(), role.clone(), version.clone());
    tokio::spawn(async move {
        bg.exact.set(cache_key, a.clone());
        if let Err(e) = bg.semantic.insert(&q, &sig, &a, &r, &v).await {
            println!("[warn] Semantic cache update failed: {e}");
        }
    });

    Ok(Json(json!({ "answer": answer, "source": "ai_engine" })))
}

async fn retrain(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Result<Json<Value>, ApiError> {
    let role = role_from_headers(&headers, &state.cfg.jwt_secret)?;
    if role != "admin" {
        return Err(ApiError(StatusCode::FORBIDDEN, "Admin access required".into()));
    }
    let bg = state.clone();
    tokio::spawn(async move {
        let old = bg.brain.active_version().await.ok();
        match bg.brain.train_all_roles().await {
            Ok(new) => {
                bg.exact.clear();
                if let (Some(old), Some(new)) = (old, new) {
                    if old != new {
                        bg.semantic.remove_generation(&old);
                    }
                }
            }
            Err(e) => println!("[brain] Retrain failed: {e}"),
        }
    });
    Ok(Json(json!({ "status": "rebuild_started", "message": "Indexes are being rebuilt for all roles." })))
}

async fn health(State(state): State<Arc<AppState>>) -> Json<Value> {
    Json(json!({
        "status": "online",
        "model": state.cfg.chat_model,
        "llm_ready": true,
        "semantic_cache_loaded": state.semantic.is_loaded().await,
    }))
}
