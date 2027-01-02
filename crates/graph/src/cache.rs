use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use anima_core::{ConditioningEntry, LatentTensor, Value};
use candle_core::{Device, Tensor};
use foldhash::{HashMap as FastMap, HashMapExt as _};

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
const DEFAULT_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024; // 2 GiB host RAM cache ceiling

fn default_max_entries() -> usize {
    std::env::var("ANIMA_CACHE_MAX_ENTRIES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CACHE_MAX_ENTRIES)
}

fn default_max_bytes() -> usize {
    std::env::var("ANIMA_CACHE_MAX_BYTES")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CACHE_MAX_BYTES)
}

fn tensor_bytes(t: &Tensor) -> usize {
    t.elem_count().saturating_mul(t.dtype().size_in_bytes())
}

fn offload_tensor_to_cpu(t: &Tensor) -> Tensor {
    if t.device().is_cpu() {
        return t.clone();
    }
    t.to_device(&Device::Cpu).unwrap_or_else(|_| t.clone())
}

fn offload_conditioning_entry(e: &ConditioningEntry) -> ConditioningEntry {
    ConditioningEntry {
        embeds: offload_tensor_to_cpu(&e.embeds),
        t5xxl_ids: e.t5xxl_ids.as_ref().map(offload_tensor_to_cpu),
        t5xxl_weights: e.t5xxl_weights.as_ref().map(offload_tensor_to_cpu),
        pooled_output: e.pooled_output.as_ref().map(offload_tensor_to_cpu),
        mask: e.mask.as_ref().map(offload_tensor_to_cpu),
        timestep_range: e.timestep_range,
        extra: e
            .extra
            .iter()
            .map(|(k, v)| (k.clone(), offload_tensor_to_cpu(v)))
            .collect(),
    }
}

/// Demote any GPU-resident tensors in `val` to CPU RAM so cached intermediates
/// never silently pin GPU VRAM across runs.
pub fn offload_value_to_cpu(val: &Value) -> Value {
    match val {
        Value::Latent(l) => {
            let needs = !l.tensor.device().is_cpu()
                || l.noise_mask.as_ref().is_some_and(|m| !m.device().is_cpu());
            if !needs {
                return Value::Latent(Arc::clone(l));
            }
            let out = LatentTensor {
                tensor: offload_tensor_to_cpu(&l.tensor),
                channels: l.channels,
                downscale_factor: l.downscale_factor,
                noise_mask: l.noise_mask.as_ref().map(offload_tensor_to_cpu),
            };
            Value::Latent(Arc::new(out))
        }
        Value::Image(t) => {
            if t.device().is_cpu() {
                Value::Image(Arc::clone(t))
            } else {
                Value::Image(Arc::new(offload_tensor_to_cpu(t)))
            }
        }
        Value::Mask(t) => {
            if t.device().is_cpu() {
                Value::Mask(Arc::clone(t))
            } else {
                Value::Mask(Arc::new(offload_tensor_to_cpu(t)))
            }
        }
        Value::Conditioning(entries) => {
            let any_gpu = entries.iter().any(|e| {
                !e.embeds.device().is_cpu()
                    || e.t5xxl_ids.as_ref().is_some_and(|t| !t.device().is_cpu())
                    || e.t5xxl_weights
                        .as_ref()
                        .is_some_and(|t| !t.device().is_cpu())
                    || e.pooled_output
                        .as_ref()
                        .is_some_and(|t| !t.device().is_cpu())
                    || e.mask.as_ref().is_some_and(|t| !t.device().is_cpu())
                    || e.extra.values().any(|t| !t.device().is_cpu())
            });
            if !any_gpu {
                return Value::Conditioning(Arc::clone(entries));
            }
            let offloaded: Vec<ConditioningEntry> =
                entries.iter().map(offload_conditioning_entry).collect();
            Value::Conditioning(Arc::new(offloaded))
        }
        other => other.clone(),
    }
}

/// Estimate the payload byte size of a cached `Value` for byte-budget LRU eviction.
pub fn estimate_value_bytes(val: &Value) -> usize {
    match val {
        Value::Latent(l) => tensor_bytes(&l.tensor) + l.noise_mask.as_ref().map_or(0, tensor_bytes),
        Value::Image(t) | Value::Mask(t) => tensor_bytes(t),
        Value::Conditioning(entries) => entries
            .iter()
            .map(|e| {
                tensor_bytes(&e.embeds)
                    + e.t5xxl_ids.as_ref().map_or(0, tensor_bytes)
                    + e.t5xxl_weights.as_ref().map_or(0, tensor_bytes)
                    + e.pooled_output.as_ref().map_or(0, tensor_bytes)
                    + e.mask.as_ref().map_or(0, tensor_bytes)
                    + e.extra.values().map(tensor_bytes).sum::<usize>()
            })
            .sum(),
        Value::Scalar(_)
        | Value::Model(_)
        | Value::Denoiser(_)
        | Value::TextEncoder(_)
        | Value::Vae(_) => 64,
    }
}

fn estimate_outputs_bytes(outputs: &HashMap<String, Value>) -> usize {
    outputs.values().map(estimate_value_bytes).sum()
}

struct CacheEntry {
    last_used: u64,
    bytes: usize,
    outputs: HashMap<String, Value>,
}

/// Content-addressed bounded LRU execution cache with automatic GPU->CPU offload
/// and byte-budget eviction so cached intermediates never pin VRAM.
pub struct ExecutionCache {
    max_entries: usize,
    max_bytes: usize,
    total_bytes: usize,
    tick: u64,
    entries: FastMap<CacheKey, CacheEntry>,
}

impl Default for ExecutionCache {
    fn default() -> Self {
        Self::with_limits(default_max_entries(), default_max_bytes())
    }
}

impl ExecutionCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(max_entries: usize) -> Self {
        Self::with_limits(max_entries, default_max_bytes())
    }

    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries,
            max_bytes,
            total_bytes: 0,
            tick: 0,
            entries: FastMap::new(),
        }
    }

    pub fn max_entries(&self) -> usize {
        self.max_entries
    }

    pub fn max_bytes(&self) -> usize {
        self.max_bytes
    }

    pub fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    fn evict_one_lru(&mut self) -> bool {
        let Some(lru_key) = self
            .entries
            .iter()
            .min_by_key(|(_, entry)| entry.last_used)
            .map(|(k, _)| k.clone())
        else {
            return false;
        };
        if let Some(removed) = self.entries.remove(&lru_key) {
            self.total_bytes = self.total_bytes.saturating_sub(removed.bytes);
            return true;
        }
        false
    }

    pub fn set_max_entries(&mut self, max_entries: usize) {
        self.max_entries = max_entries.max(1);
        while self.entries.len() > self.max_entries {
            if !self.evict_one_lru() {
                break;
            }
        }
    }

    pub fn set_max_bytes(&mut self, max_bytes: usize) {
        self.max_bytes = max_bytes;
        while self.entries.len() > 1 && self.total_bytes > self.max_bytes {
            if !self.evict_one_lru() {
                break;
            }
        }
    }

    /// Look up `key` and update its LRU access timestamp.
    pub fn get(&mut self, key: &CacheKey) -> Option<&HashMap<String, Value>> {
        self.tick = self.tick.wrapping_add(1);
        let t = self.tick;
        let entry = self.entries.get_mut(key)?;
        entry.last_used = t;
        Some(&entry.outputs)
    }

    /// Read-only lookup without updating LRU recency.
    pub fn peek(&self, key: &CacheKey) -> Option<&HashMap<String, Value>> {
        self.entries.get(key).map(|e| &e.outputs)
    }

    pub fn insert(&mut self, key: CacheKey, outputs: HashMap<String, Value>) {
        if self.max_entries == 0 {
            return;
        }
        let offloaded: HashMap<String, Value> = outputs
            .into_iter()
            .map(|(k, v)| (k, offload_value_to_cpu(&v)))
            .collect();
        let entry_bytes = estimate_outputs_bytes(&offloaded);
        if let Some(prev) = self.entries.remove(&key) {
            self.total_bytes = self.total_bytes.saturating_sub(prev.bytes);
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= self.max_entries
                || (self.max_bytes > 0
                    && self.total_bytes.saturating_add(entry_bytes) > self.max_bytes))
        {
            if !self.evict_one_lru() {
                break;
            }
        }
        self.tick = self.tick.wrapping_add(1);
        self.total_bytes = self.total_bytes.saturating_add(entry_bytes);
        self.entries.insert(
            key,
            CacheEntry {
                last_used: self.tick,
                bytes: entry_bytes,
                outputs: offloaded,
            },
        );
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.total_bytes = 0;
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

    #[test]
    fn execution_cache_evicts_by_byte_budget() -> anyhow::Result<()> {
        let t1 =
            candle_core::Tensor::zeros((1, 16, 1, 8, 8), candle_core::DType::F32, &Device::Cpu)?;
        let t2 =
            candle_core::Tensor::zeros((1, 16, 1, 8, 8), candle_core::DType::F32, &Device::Cpu)?;
        // Each tensor is 16 * 8 * 8 * 4 = 4096 bytes. Cap at 6000 bytes so only 1 fits.
        let mut cache = ExecutionCache::with_limits(8, 6000);
        let k1 = CacheKey([10u8; 32]);
        let k2 = CacheKey([20u8; 32]);

        cache.insert(
            k1.clone(),
            HashMap::from([(
                "latent".into(),
                Value::Latent(Arc::new(LatentTensor::new(t1, 16, 8))),
            )]),
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), 4096);

        cache.insert(
            k2.clone(),
            HashMap::from([(
                "latent".into(),
                Value::Latent(Arc::new(LatentTensor::new(t2, 16, 8))),
            )]),
        );
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), 4096);
        assert!(cache.peek(&k1).is_none());
        assert!(cache.peek(&k2).is_some());
        Ok(())
    }
}
