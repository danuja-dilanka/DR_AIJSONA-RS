//! Brute-force cosine vector store with binary persistence.
//!
//! Replaces FAISS. Exact search over every entry. Fine for the data sizes this app
//! targets; for millions of rows, swap in an approximate index (HNSW) behind the same API.

use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter};
use std::path::Path;

use serde::{de::DeserializeOwned, Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct Entry<M> {
    pub embedding: Vec<f32>, // L2-normalised, so a dot product is the cosine
    pub payload: M,
}

#[derive(Serialize, Deserialize, Clone)]
pub struct VectorStore<M> {
    entries: Vec<Entry<M>>,
}

fn normalise(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm == 0.0 {
        v.to_vec()
    } else {
        v.iter().map(|x| x / norm).collect()
    }
}

impl<M> Default for VectorStore<M> {
    fn default() -> Self {
        VectorStore { entries: Vec::new() }
    }
}

impl<M> VectorStore<M> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn push(&mut self, embedding: &[f32], payload: M) {
        self.entries.push(Entry { embedding: normalise(embedding), payload });
    }

    /// Top `k` payloads by cosine similarity, best first. Ties keep insertion order.
    pub fn search(&self, query: &[f32], k: usize) -> Vec<(f32, &M)> {
        if k == 0 || self.entries.is_empty() {
            return Vec::new();
        }
        let q = normalise(query);
        let mut scored: Vec<(f32, usize)> = self
            .entries
            .iter()
            .enumerate()
            .map(|(i, e)| (dot(&e.embedding, &q), i))
            .collect();
        let order = |a: &(f32, usize), b: &(f32, usize)| {
            b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal).then(a.1.cmp(&b.1))
        };
        let k = k.min(scored.len());
        if k < scored.len() {
            scored.select_nth_unstable_by(k - 1, order);
            scored.truncate(k);
        }
        scored.sort_by(order);
        scored.into_iter().map(|(s, i)| (s, &self.entries[i].payload)).collect()
    }
}

impl<M: Serialize + DeserializeOwned> VectorStore<M> {
    pub fn save(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let tmp = path.with_extension("tmp");
        {
            let mut w = BufWriter::new(File::create(&tmp)?);
            bincode::serialize_into(&mut w, self).map_err(io::Error::other)?;
        }
        fs::rename(tmp, path) // atomic on the same filesystem
    }

    pub fn load(path: &Path) -> io::Result<Self> {
        let r = BufReader::new(File::open(path)?);
        bincode::deserialize_from(r).map_err(io::Error::other)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
