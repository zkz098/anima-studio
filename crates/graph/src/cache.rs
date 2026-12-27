use std::collections::{BTreeMap, HashMap};

use anima_core::Value;

/// Deterministic content-addressed cache key computed via BLAKE3.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey(pub [u8; 32]);

impl CacheKey {
    pub fn compute(
        node_type: &str,
        params: &HashMap<String, serde_json::Value>,
        upstream_keys: &BTreeMap<String, CacheKey>,
    ) -> Self {
        let mut hasher = blake3::Hasher::new();
        hasher.update(node_type.as_bytes());
        hasher.update(&[0]);

        // Sort parameter keys for deterministic hashing.
        let sorted_params: BTreeMap<&String, &serde_json::Value> = params.iter().collect();
        if let Ok(bytes) = serde_json::to_vec(&sorted_params) {
            hasher.update(&bytes);
        }
        hasher.update(&[0]);

        for (port, key) in upstream_keys {
            hasher.update(port.as_bytes());
            hasher.update(b"=");
            hasher.update(&key.0);
            hasher.update(b";");
        }

        Self(*hasher.finalize().as_bytes())
    }
}

/// Content-addressed execution cache storing zero-copy `Arc`-backed node outputs.
#[derive(Default)]
pub struct ExecutionCache {
    entries: HashMap<CacheKey, HashMap<String, Value>>,
}

impl ExecutionCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get(&self, key: &CacheKey) -> Option<&HashMap<String, Value>> {
        self.entries.get(key)
    }

    pub fn insert(&mut self, key: CacheKey, outputs: HashMap<String, Value>) {
        self.entries.insert(key, outputs);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }
}
