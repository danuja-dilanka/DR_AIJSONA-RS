//! Index generations, per-role retrievers and entity signatures.
//!
//! Port of `src/brain.py` (fixed revision). Each rebuild writes every role index into
//! `<faiss_base>/<generation>/<role>/index.bin`, then points `current_version.json` at
//! it. Readers see either the old generation or the new one, never a mix.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex as StdMutex};

use anyhow::Result;
use serde_json::Value;
use tokio::sync::Mutex;

use crate::embed::Embedder;
use crate::loader::{tokenize, Loader};
use crate::vector::VectorStore;

pub type RoleIndex = Arc<VectorStore<String>>;

#[derive(Default)]
struct Active {
    version: Option<String>,
    retrievers: HashMap<String, Option<RoleIndex>>,
    vocab: Option<Arc<BTreeSet<String>>>,
}

pub struct Brain {
    base: PathBuf,
    policy_file: PathBuf,
    embedder: Arc<dyn Embedder>,
    loader: Arc<StdMutex<Loader>>,
    state: Mutex<Active>,
    train_lock: Mutex<()>,
}

impl Brain {
    pub fn new(base: PathBuf, policy_file: PathBuf, loader: Loader, embedder: Arc<dyn Embedder>) -> Self {
        Brain {
            base,
            policy_file,
            embedder,
            loader: Arc::new(StdMutex::new(loader)),
            state: Mutex::new(Active::default()),
            train_lock: Mutex::new(()),
        }
    }

    fn version_file(&self) -> PathBuf {
        self.base.join("current_version.json")
    }

    fn read_version(&self) -> Option<String> {
        let text = fs::read_to_string(self.version_file()).ok()?;
        let v: Value = serde_json::from_str(&text).ok()?;
        v.get("version")?.as_str().map(str::to_owned)
    }

    fn write_version(&self, version: &str) -> Result<()> {
        fs::create_dir_all(&self.base)?;
        let tmp = self.version_file().with_extension("json.tmp");
        fs::write(&tmp, serde_json::json!({ "version": version }).to_string())?;
        fs::rename(tmp, self.version_file())?; // atomic switch
        Ok(())
    }

    pub fn base_dir(&self) -> &Path {
        &self.base
    }

    fn role_dir(&self, version: &str, role: &str) -> PathBuf {
        self.base.join(version).join(role)
    }

    /// The generation being served. Creates one if none exists, and drops caches when it changes.
    pub async fn active_version(&self) -> Result<String> {
        let mut st = self.state.lock().await;
        let version = match self.read_version() {
            Some(v) => v,
            None => {
                let v = new_generation_id();
                self.write_version(&v)?;
                v
            }
        };
        if st.version.as_deref() != Some(version.as_str()) {
            self.loader.lock().unwrap().clear_cache();
            *st = Active { version: Some(version.clone()), ..Default::default() };
        }
        Ok(version)
    }

    /// Retriever for `role` in the active generation. `None` if the role has no documents.
    pub async fn get_retriever(&self, role: &str) -> Result<Option<RoleIndex>> {
        let version = self.active_version().await?;
        let mut st = self.state.lock().await;
        if !st.retrievers.contains_key(role) {
            let index = match load_index(&self.role_dir(&version, role)) {
                Some(index) => Some(Arc::new(index)),
                None => self.build_role(&version, role).await?,
            };
            st.retrievers.insert(role.to_owned(), index);
        }
        Ok(st.retrievers[role].clone())
    }

    async fn build_role(&self, version: &str, role: &str) -> Result<Option<RoleIndex>> {
        // Load documents in a block so the std mutex is released before any await.
        let documents = { self.loader.lock().unwrap().load_documents(role) };
        if documents.is_empty() {
            println!("[brain] No documents for role '{role}'. No index written.");
            return Ok(None);
        }
        let texts: Vec<String> = documents.iter().map(|d| d.page_content.clone()).collect();
        let embeddings = self.embedder.embed(&texts).await?;

        let mut store = VectorStore::new();
        for (text, emb) in texts.into_iter().zip(&embeddings) {
            store.push(emb, text);
        }
        store.save(&self.role_dir(version, role).join("index.bin"))?;
        println!("[brain] Index built for role '{role}' ({} docs).", documents.len());
        Ok(Some(Arc::new(store)))
    }

    /// Entity words in a question: any token found in the data, or containing a digit.
    /// Two questions may share a semantic answer only when these match.
    pub async fn entity_signature(&self, question: &str) -> Result<String> {
        self.active_version().await?;
        let vocab = {
            let mut st = self.state.lock().await;
            if st.vocab.is_none() {
                st.vocab = Some(Arc::new(self.loader.lock().unwrap().vocabulary()));
            }
            st.vocab.clone().unwrap()
        };
        let entities: BTreeSet<String> = tokenize(question)
            .into_iter()
            .filter(|t| vocab.contains(t) || t.chars().any(|c| c.is_ascii_digit()))
            .collect();
        Ok(entities.into_iter().collect::<Vec<_>>().join(" "))
    }

    /// Build a new generation for every role in the policy file, then switch to it.
    /// Returns the new generation id, or `None` if there is no policy file.
    pub async fn train_all_roles(&self) -> Result<Option<String>> {
        let _guard = self.train_lock.lock().await; // one rebuild at a time; queries continue
        let Some(roles) = self.policy_roles() else {
            println!("[brain] Policy file not found: {}", self.policy_file.display());
            return Ok(None);
        };
        println!("[brain] Starting retrain for roles: {roles:?}");

        let old = self.read_version();
        self.loader.lock().unwrap().clear_cache();
        let new = new_generation_id();
        for role in &roles {
            self.build_role(&new, role).await?;
        }
        self.write_version(&new)?;
        self.active_version().await?;

        if let Some(old) = old.filter(|o| o != &new) {
            let _ = fs::remove_dir_all(self.base.join(old));
        }
        println!("[brain] Retrain complete.");
        Ok(Some(new))
    }

    /// Every role named in the policy file, plus "public". Sorted.
    fn policy_roles(&self) -> Option<Vec<String>> {
        let text = fs::read_to_string(&self.policy_file).ok()?;
        let root: Value = serde_json::from_str(&text).ok()?;
        let mut roles: BTreeSet<String> = BTreeSet::from(["public".to_owned()]);
        if let Some(policies) = root.get("policies").and_then(Value::as_object) {
            for list in policies.values() {
                for r in list.as_array().into_iter().flatten() {
                    if let Some(s) = r.as_str() {
                        roles.insert(s.to_owned());
                    }
                }
            }
        }
        Some(roles.into_iter().collect())
    }

}

fn load_index(dir: &Path) -> Option<VectorStore<String>> {
    let path = dir.join("index.bin");
    if !path.exists() {
        return None;
    }
    match VectorStore::load(&path) {
        Ok(s) => Some(s),
        Err(e) => {
            println!("[brain] Failed to load index at {}: {e}", path.display());
            None
        }
    }
}

fn new_generation_id() -> String {
    uuid::Uuid::new_v4().simple().to_string()
}
