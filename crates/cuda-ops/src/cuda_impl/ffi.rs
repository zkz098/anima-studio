#![allow(dead_code, non_camel_case_types, non_snake_case, clippy::all)]

include!(concat!(env!("OUT_DIR"), "/anima_ops_bindings.rs"));

#[doc(hidden)]
pub fn clear_nvfp4_delayed_amax_cache() {
    // SAFETY: clears the process-global delayed-amax cache map (synchronized internally by `st.mu`).
    unsafe { anima_nvfp4_clear_delayed_amax_cache() };
}
