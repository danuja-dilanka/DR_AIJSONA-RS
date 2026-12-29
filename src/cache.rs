//! Exact-match answer cache with a per-entry TTL. In memory only; Python used diskcache,
//! which persisted across restarts.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub struct ExactCache {
    ttl: Duration,
    inner: Mutex<HashMap<String, (Instant, String)>>,
}

impl ExactCache {
    pub fn new(ttl: Duration) -> Self {
        ExactCache { ttl, inner: Mutex::new(HashMap::new()) }
    }

    pub fn get(&self, key: &str) -> Option<String> {
        let mut map = self.inner.lock().unwrap();
        match map.get(key) {
            Some((expires, value)) if *expires > Instant::now() && !value.is_empty() => Some(value.clone()),
            Some(_) => {
                map.remove(key);
                None
            }
            None => None,
        }
    }

    pub fn set(&self, key: String, value: String) {
        self.inner.lock().unwrap().insert(key, (Instant::now() + self.ttl, value));
    }

    pub fn clear(&self) {
        self.inner.lock().unwrap().clear();
    }
}
