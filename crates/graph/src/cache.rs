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

const DEFAULT_CACHE_MAX_ENTRIES: usize = 64;

fn default_max_entries() -> usize {
    std::env::var("ANIMA_CACHE_MAX_ENTRIES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CACHE_MAX_ENTRIES)
}

/// Content-addressed bounded LRU execution cache storing zero-copy `Arc`-backed node outputs.
pub struct ExecutionCache {
    max_entries: usize,
    tick: u64,
    entries: HashMap<CacheKey, (u64, HashMap<String, Value>)>,
}

impl Default for ExecutionCache {
    fn default() -> Self {
        Self::with_capacity(default_max_entries())
    }
}

impl ExecutionCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(max_entries: usize) -> Self {
        Self {
            max_entries,
            tick: 0,
            entries: HashMap::new(),
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn set_max_entries(&mut self, max_entries: usize) {
        self.max_entries = max_entries.max(1);
        while self.entries.len() > self.max_entries {
            let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (last_used, _))| *last_used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.entries.remove(&lru_key);
        }
    }

    /// Look up `key` and update its LRU access timestamp.
    pub fn get(&mut self, key: &CacheKey) -> Option<&HashMap<String, Value>> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        let entry = self.entries.get_mut(key)?;
        entry.0 = t;
        Some(&entry.1)
    }

    /// Read-only lookup without updating LRU recency.
    pub fn peek(&self, key: &CacheKey) -> Option<&HashMap<String, Value>> {
        self.entries.get(key).map(|(_, v)| v)
    }

    pub fn insert(&mut self, key: CacheKey, outputs: HashMap<String, Value>) {
        if self.max_entries == 0 {
            return;
        }
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        if !self.entries.contains_key(&key)
            && self.entries.len() >= self.max_entries
            && let Some(lru_key) = self
                .entries
                .iter()
                .min_by_key(|(_, (last_used, _))| *last_used)
                .map(|(k, _)| k.clone())
        {
            self.entries.remove(&lru_key);
        }
        self.entries.insert(key, (t, outputs));
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.tick = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn param_map(entries: Vec<(String, i64)>) -> HashMap<String, serde_json::Value> {
        entries
            .into_iter()
            .map(|(k, v)| (k, serde_json::json!(v)))
            .collect()
    }

    proptest! {
        #[test]
        fn cache_key_is_insertion_order_independent(
            node_type in "[a-zA-Z0-9_.]{1,16}",
            mut entries in prop::collection::btree_map("[a-z]{1,8}", -1000i64..1000i64, 0..12),
            upstream_pairs in prop::collection::btree_map("[a-z]{1,6}", any::<[u8; 32]>(), 0..6),
        ) {
            let fwd: Vec<(String, i64)> = entries.iter().map(|(k, v)| (k.clone(), *v)).collect();
            entries.clear();
            let rev: Vec<(String, i64)> = fwd.iter().rev().cloned().collect();
            let upstream: BTreeMap<String, CacheKey> = upstream_pairs
                .into_iter()
                .map(|(k, b)| (k, CacheKey(b)))
                .collect();

            let k1 = CacheKey::compute(&node_type, &param_map(fwd), &upstream);
            let k2 = CacheKey::compute(&node_type, &param_map(rev), &upstream);
            prop_assert_eq!(k1, k2);
        }

        #[test]
        fn cache_key_changes_with_node_type(
            a in "[a-z]{1,12}",
            b in "[a-z]{1,12}",
        ) {
            prop_assume!(a != b);
            let params = HashMap::new();
            let upstream = BTreeMap::new();
            prop_assert_ne!(
                CacheKey::compute(&a, &params, &upstream),
                CacheKey::compute(&b, &params, &upstream),
            );
        }

        #[test]
        fn cache_key_changes_with_param_value(
            key in "[a-z]{1,8}",
            v1 in -10_000i64..10_000i64,
            v2 in -10_000i64..10_000i64,
        ) {
            prop_assume!(v1 != v2);
            let upstream = BTreeMap::new();
            let p1 = HashMap::from([(key.clone(), serde_json::json!(v1))]);
            let p2 = HashMap::from([(key, serde_json::json!(v2))]);
            prop_assert_ne!(
                CacheKey::compute("test.Node", &p1, &upstream),
                CacheKey::compute("test.Node", &p2, &upstream),
            );
        }

        #[test]
        fn cache_key_changes_with_upstream_key(
            port in "[a-z]{1,8}",
            u1 in any::<[u8; 32]>(),
            u2 in any::<[u8; 32]>(),
        ) {
            prop_assume!(u1 != u2);
            let params = HashMap::new();
            let up1 = BTreeMap::from([(port.clone(), CacheKey(u1))]);
            let up2 = BTreeMap::from([(port, CacheKey(u2))]);
            prop_assert_ne!(
                CacheKey::compute("test.Node", &params, &up1),
                CacheKey::compute("test.Node", &params, &up2),
            );
        }
    }

    #[test]
    fn execution_cache_evicts_lru_entry() {
        let mut cache = ExecutionCache::with_capacity(2);
        let k1 = CacheKey([1u8; 32]);
        let k2 = CacheKey([2u8; 32]);
        let k3 = CacheKey([3u8; 32]);

        cache.insert(k1.clone(), HashMap::new());
        cache.insert(k2.clone(), HashMap::new());
        // Touch k1 so k2 becomes least-recently-used.
        assert!(cache.get(&k1).is_some());
        cache.insert(k3.clone(), HashMap::new());

        assert_eq!(cache.len(), 2);
        assert!(cache.peek(&k1).is_some());
        assert!(cache.peek(&k2).is_none());
        assert!(cache.peek(&k3).is_some());
    }

    #[test]
    fn execution_cache_zero_capacity_stores_nothing() {
        let mut cache = ExecutionCache::with_capacity(0);
        let k1 = CacheKey([1u8; 32]);
        cache.insert(k1.clone(), HashMap::new());
        assert!(cache.is_empty());
        assert!(cache.get(&k1).is_none());
    }
}
