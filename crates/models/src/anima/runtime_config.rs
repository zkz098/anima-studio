use std::path::PathBuf;
use std::sync::RwLock;
use std::sync::atomic::{AtomicU8, Ordering};

static TOKENIZER_DIR_OVERRIDE: RwLock<Option<PathBuf>> = RwLock::new(None);
// Tri-state encoding: 0 = env default, 1 = forced false, 2 = forced true.
static VAE_FLASH_ATTN_OVERRIDE: AtomicU8 = AtomicU8::new(0);
static NVFP4_FUSED_QKV_OVERRIDE: AtomicU8 = AtomicU8::new(0);
static SAGE_QKV_ROPE_OVERRIDE: AtomicU8 = AtomicU8::new(0);
static FBCACHE_COND_GRAPH_OVERRIDE: AtomicU8 = AtomicU8::new(0);

fn encode_bool_override(value: Option<bool>) -> u8 {
    match value {
        None => 0,
        Some(false) => 1,
        Some(true) => 2,
    }
}

fn decode_bool_override(slot: &AtomicU8, env_default: impl FnOnce() -> bool) -> bool {
    match slot.load(Ordering::Relaxed) {
        1 => false,
        2 => true,
        _ => env_default(),
    }
}

pub fn set_tokenizer_dir_override(dir: Option<PathBuf>) {
    if let Ok(mut slot) = TOKENIZER_DIR_OVERRIDE.write() {
        *slot = dir;
    }
}

pub fn tokenizer_dir_override() -> Option<PathBuf> {
    TOKENIZER_DIR_OVERRIDE
        .read()
        .ok()
        .and_then(|slot| slot.clone())
}

pub fn set_vae_flash_attn_override(enabled: Option<bool>) {
    VAE_FLASH_ATTN_OVERRIDE.store(encode_bool_override(enabled), Ordering::Relaxed);
}

pub fn use_vae_flash_attn() -> bool {
    decode_bool_override(&VAE_FLASH_ATTN_OVERRIDE, || {
        std::env::var_os("ANIMA_NO_VAE_FLASH_ATTN").is_none()
    })
}

pub fn set_nvfp4_fused_qkv_override(enabled: Option<bool>) {
    NVFP4_FUSED_QKV_OVERRIDE.store(encode_bool_override(enabled), Ordering::Relaxed);
}

pub fn use_nvfp4_fused_qkv() -> bool {
    decode_bool_override(&NVFP4_FUSED_QKV_OVERRIDE, || {
        std::env::var_os("ANIMA_NO_NVFP4_FUSED_QKV").is_none()
    })
}

pub fn set_sage_qkv_rope_override(enabled: Option<bool>) {
    SAGE_QKV_ROPE_OVERRIDE.store(encode_bool_override(enabled), Ordering::Relaxed);
}

pub fn use_sage_qkv_rope() -> bool {
    decode_bool_override(&SAGE_QKV_ROPE_OVERRIDE, || {
        std::env::var_os("ANIMA_NO_SAGE_QKV_ROPE").is_none()
    })
}

pub fn set_fbcache_cond_graph_override(enabled: Option<bool>) {
    FBCACHE_COND_GRAPH_OVERRIDE.store(encode_bool_override(enabled), Ordering::Relaxed);
}

pub fn use_fbcache_cond_graph() -> bool {
    decode_bool_override(&FBCACHE_COND_GRAPH_OVERRIDE, || {
        std::env::var_os("ANIMA_FBCACHE_COND_GRAPH").is_some()
    })
}
