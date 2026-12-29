//! DR_AIJSONA: policy-aware question answering over JSON records.
//! Rust port of the Python service. See README.md for the differences.

pub mod api;
pub mod brain;
pub mod cache;
pub mod config;
pub mod embed;
pub mod loader;
pub mod rerank;
pub mod semantic;
pub mod vector;

pub use api::{router, AppState};
