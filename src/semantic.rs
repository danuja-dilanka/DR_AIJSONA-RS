//! Semantic answer cache. One store per (generation, role), with file locking so several
//! worker processes can write safely.
//!
//! Unlike the Python version, the stored vector is the embedding of the *question*, not
//! of the answer. An incoming question is compared with earlier questions. An answer is
//! reused only when role, generation and entity signature all match.

use std::collections::HashMap;
use std::fs::{self, File};
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use tokio::sync::Mutex;

use crate::embed::Embedder;
use crate::vector::VectorStore;

#[derive(Serialize, Deserialize, Clone)]
pub struct SemanticEntry {
    pub question: String,
    pub answer: String,
    pub role: String,
    pub version: String,
    pub signature: String,
}

pub struct SemanticCache {
    base: PathBuf,
    embedder: Arc<dyn Embedder>,
    threshold: f32,
    loaded: Mutex<HashMap<(String, String), Arc<VectorStore<SemanticEntry>>>>,
}

impl SemanticCache {
    pub fn new(base: PathBuf, embedder: Arc<dyn Embedder>, threshold: f32) -> Self {
        SemanticCache { base, embedder, threshold, loaded: Mutex::new(HashMap::new()) }
    }

    fn store_path(&self, version: &str, role: &str) -> PathBuf {
        self.base.join(version).join(format!("{role}.bin"))
    }

    fn lock_path(&self, version: &str, role: &str) -> PathBuf {
        self.base.join(version).join(format!("{role}.lock"))
    }

    /// Whether any store is loaded in this process.
    pub async fn is_loaded(&self) -> bool {
        !self.loaded.lock().await.is_empty()
    }

    /// Cached answer for `question`, if one matches on role, generation and signature.
    pub async fn check(&self, question: &str, signature: &str, role: &str, version: &str) -> Result<Option<String>> {
        let Some(store) = self.load(version, role).await? else {
            return Ok(None);
        };
        let query = self.embedder.embed(&[question.to_owned()]).await?;
        let Some(query) = query.first() else {
            return Ok(None);
        };
        for (score, entry) in store.search(query, 5) {
            if score < self.threshold {
                break; // results are sorted best first
            }
            if entry.role == role && entry.version == version && entry.signature == signature {
                return Ok(Some(entry.answer.clone()));
            }
        }
        Ok(None)
    }

    async fn load(&self, version: &str, role: &str) -> Result<Option<Arc<VectorStore<SemanticEntry>>>> {
        let mut loaded = self.loaded.lock().await;
        loaded.retain(|(v, _), _| v == version); // forget older generations
        let key = (version.to_owned(), role.to_owned());
        if let Some(store) = loaded.get(&key) {
            return Ok(Some(store.clone()));
        }
        let path = self.store_path(version, role);
        if !path.exists() {
            return Ok(None);
        }
        match VectorStore::load(&path) {
            Ok(store) => {
                let store = Arc::new(store);
                loaded.insert(key, store.clone());
                Ok(Some(store))
            }
            Err(e) => {
                println!("[warn] Could not load semantic cache for '{role}': {e}");
                Ok(None)
            }
        }
    }

    /// Store an answer. Re-reads the file under an exclusive lock first, so writes from
    /// other workers are not lost.
    pub async fn insert(&self, question: &str, signature: &str, answer: &str, role: &str, version: &str) -> Result<()> {
        let embedding = self.embedder.embed(&[question.to_owned()]).await?;
        let Some(embedding) = embedding.into_iter().next() else {
            return Ok(());
        };
        let entry = SemanticEntry {
            question: question.to_owned(),
            answer: answer.to_owned(),
            role: role.to_owned(),
            version: version.to_owned(),
            signature: signature.to_owned(),
        };
        let path = self.store_path(version, role);
        let lock_path = self.lock_path(version, role);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }

        let store = tokio::task::spawn_blocking(move || -> Result<VectorStore<SemanticEntry>> {
            let lock = File::create(&lock_path)?;
            lock.lock_exclusive()?;
            let mut store = if path.exists() {
                VectorStore::load(&path)?
            } else {
                VectorStore::new()
            };
            store.push(&embedding, entry);
            store.save(&path)?;
            lock.unlock()?;
            Ok(store)
        })
        .await??;

        self.loaded
            .lock()
            .await
            .insert((version.to_owned(), role.to_owned()), Arc::new(store));
        Ok(())
    }

    /// Delete the store for a generation that has been replaced.
    pub fn remove_generation(&self, version: &str) {
        let _ = fs::remove_dir_all(self.base.join(version));
    }
}
