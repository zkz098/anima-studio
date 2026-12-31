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
}
