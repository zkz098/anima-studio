use std::collections::HashSet;

use anyhow::Result;
use candle_core::{DType, Device, Tensor};
use safetensors::SafeTensors;

use super::dequant::view_to_tensor;

/// Collected module base keys supporting standard LoRA, DoRA, LoHa, and LoKr formats.
pub(crate) fn collect_lycoris_bases(st: &SafeTensors<'_>) -> HashSet<String> {
    let mut bases = HashSet::new();
    for name in st.names() {
        for suffix in [
            ".lora_down.weight",
            ".lora_A.weight",
            ".hada_w1_a",
            ".lokr_w1",
            ".lokr_w1_a",
        ] {
            if let Some(base) = name.strip_suffix(suffix) {
                bases.insert(base.to_string());
            }
        }
    }
    bases
}

pub(crate) fn has_dora_scale(st: &SafeTensors<'_>, base: &str) -> bool {
    st.tensor(&format!("{base}.dora_scale")).is_ok()
}

fn read_alpha(st: &SafeTensors<'_>, base: &str) -> Option<f64> {
    st.tensor(&format!("{base}.alpha"))
        .ok()
        .and_then(|v| view_to_tensor(&v, &Device::Cpu, DType::F32).ok())
        .and_then(|t| t.to_scalar::<f32>().ok())
        .map(|a| a as f64)
}

fn read_dora_scale(st: &SafeTensors<'_>, base: &str, device: &Device) -> Option<Tensor> {
    st.tensor(&format!("{base}.dora_scale"))
        .ok()
        .and_then(|v| view_to_tensor(&v, device, DType::F32).ok())
}

/// Compute `kron(a, b)` for 2D F32 tensors `[m, n]` and `[p, q]` -> `[m*p, n*q]`.
pub(crate) fn kronecker_2d(a: &Tensor, b: &Tensor) -> Result<Tensor> {
    let (m, n) = a.dims2()?;
    let (p, q) = b.dims2()?;
    let a4 = a.reshape((m, 1, n, 1))?;
    let b4 = b.reshape((1, p, 1, q))?;
    Ok(a4.broadcast_mul(&b4)?.reshape((m * p, n * q))?)
}

fn extract_standard_lora_delta(
    st: &SafeTensors<'_>,
    base: &str,
    strength: f32,
    device: &Device,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let (down_key, up_key) = if st.tensor(&format!("{base}.lora_down.weight")).is_ok() {
        (
            format!("{base}.lora_down.weight"),
            format!("{base}.lora_up.weight"),
        )
    } else if st.tensor(&format!("{base}.lora_A.weight")).is_ok() {
        (
            format!("{base}.lora_A.weight"),
            format!("{base}.lora_B.weight"),
        )
    } else {
        return Ok(None);
    };
    let down_v = st.tensor(&down_key)?;
    let up_v = st.tensor(&up_key)?;
    let down = view_to_tensor(&down_v, device, DType::F32)?;
    let up = view_to_tensor(&up_v, device, DType::F32)?;
    let rank = down.dims()[0] as f64;
    let alpha = read_alpha(st, base);
    let scale = (strength as f64) * (alpha.unwrap_or(rank) / rank.max(1.0));
    let delta = (up.matmul(&down)? * scale)?;
    let dora = read_dora_scale(st, base, device);
    Ok(Some((delta, dora)))
}

fn extract_loha_delta(
    st: &SafeTensors<'_>,
    base: &str,
    strength: f32,
    device: &Device,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let Ok(w1a_v) = st.tensor(&format!("{base}.hada_w1_a")) else {
        return Ok(None);
    };
    let Ok(w1b_v) = st.tensor(&format!("{base}.hada_w1_b")) else {
        return Ok(None);
    };
    let Ok(w2a_v) = st.tensor(&format!("{base}.hada_w2_a")) else {
        return Ok(None);
    };
    let Ok(w2b_v) = st.tensor(&format!("{base}.hada_w2_b")) else {
        return Ok(None);
    };
    let w1a = view_to_tensor(&w1a_v, device, DType::F32)?;
    let w1b = view_to_tensor(&w1b_v, device, DType::F32)?;
    let w2a = view_to_tensor(&w2a_v, device, DType::F32)?;
    let w2b = view_to_tensor(&w2b_v, device, DType::F32)?;
    let rank = w1b.dims()[0] as f64;
    let alpha = read_alpha(st, base);
    let scale = (strength as f64) * (alpha.unwrap_or(rank) / rank.max(1.0));
    let prod = w1a.matmul(&w1b)?.mul(&w2a.matmul(&w2b)?)?;
    let delta = (prod * scale)?;
    let dora = read_dora_scale(st, base, device);
    Ok(Some((delta, dora)))
}

fn extract_lokr_delta(
    st: &SafeTensors<'_>,
    base: &str,
    strength: f32,
    device: &Device,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    let (w1, r1) = if let Ok(v) = st.tensor(&format!("{base}.lokr_w1")) {
        (view_to_tensor(&v, device, DType::F32)?, None)
    } else if let (Ok(va), Ok(vb)) = (
        st.tensor(&format!("{base}.lokr_w1_a")),
        st.tensor(&format!("{base}.lokr_w1_b")),
    ) {
        let a = view_to_tensor(&va, device, DType::F32)?;
        let b = view_to_tensor(&vb, device, DType::F32)?;
        let r = b.dims()[0] as f64;
        (a.matmul(&b)?, Some(r))
    } else {
        return Ok(None);
    };

    let (w2, r2) = if let Ok(v) = st.tensor(&format!("{base}.lokr_w2")) {
        (view_to_tensor(&v, device, DType::F32)?, None)
    } else if let (Ok(va), Ok(vb)) = (
        st.tensor(&format!("{base}.lokr_w2_a")),
        st.tensor(&format!("{base}.lokr_w2_b")),
    ) {
        let a = view_to_tensor(&va, device, DType::F32)?;
        let b = view_to_tensor(&vb, device, DType::F32)?;
        let r = b.dims()[0] as f64;
        (a.matmul(&b)?, Some(r))
    } else {
        return Ok(None);
    };

    let scale = match (r1.or(r2), read_alpha(st, base)) {
        (Some(rank), Some(alpha)) => (strength as f64) * (alpha / rank.max(1.0)),
        _ => strength as f64,
    };
    let delta = (kronecker_2d(&w1, &w2)? * scale)?;
    let dora = read_dora_scale(st, base, device);
    Ok(Some((delta, dora)))
}

/// Extract an F32 weight delta (plus optional `dora_scale`) for standard LoRA, DoRA, LoHa, or LoKr.
pub(crate) fn compute_lycoris_delta(
    st: &SafeTensors<'_>,
    base: &str,
    strength: f32,
    device: &Device,
) -> Result<Option<(Tensor, Option<Tensor>)>> {
    if let Some(res) = extract_standard_lora_delta(st, base, strength, device)? {
        return Ok(Some(res));
    }
    if let Some(res) = extract_loha_delta(st, base, strength, device)? {
        return Ok(Some(res));
    }
    extract_lokr_delta(st, base, strength, device)
}

/// Merge `delta` onto `orig` weight, applying DoRA row-wise magnitude renormalization if present.
pub(crate) fn apply_dora_or_delta(
    orig: &Tensor,
    delta: &Tensor,
    dora_scale: Option<&Tensor>,
    target_dtype: DType,
) -> Result<Tensor> {
    let merged = (orig.to_dtype(DType::F32)? + delta)?;
    let out = if let Some(ds) = dora_scale {
        let out_dim = merged.dims()[0];
        let norm = (merged.sqr()?.sum_keepdim(1)? + 1e-12)?.sqrt()?;
        let ds_col = ds.to_dtype(DType::F32)?.reshape((out_dim, 1))?;
        merged.broadcast_mul(&ds_col.broadcast_div(&norm)?)?
    } else {
        merged
    };
    Ok(out.to_dtype(target_dtype)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kronecker_product_matches_formula() -> Result<()> {
        let a = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (2, 2), &Device::Cpu)?;
        let b = Tensor::from_vec(vec![0.0f32, 5.0, 6.0, 7.0], (2, 2), &Device::Cpu)?;
        let k = kronecker_2d(&a, &b)?;
        assert_eq!(k.dims2()?, (4, 4));
        let vals = k.flatten_all()?.to_vec1::<f32>()?;
        let expected = vec![
            0.0, 5.0, 0.0, 10.0, 6.0, 7.0, 12.0, 14.0, 0.0, 15.0, 0.0, 20.0, 18.0, 21.0, 24.0, 28.0,
        ];
        assert_eq!(vals, expected);
        Ok(())
    }

    #[test]
    fn dora_renormalizes_rows_to_target_scale() -> Result<()> {
        let orig = Tensor::from_vec(vec![3.0f32, 4.0, 0.0, 2.0], (2, 2), &Device::Cpu)?;
        let delta = Tensor::zeros((2, 2), DType::F32, &Device::Cpu)?;
        let dora_scale = Tensor::from_vec(vec![10.0f32, 6.0], (2,), &Device::Cpu)?;
        let out = apply_dora_or_delta(&orig, &delta, Some(&dora_scale), DType::F32)?;
        let vals = out.flatten_all()?.to_vec1::<f32>()?;
        // Row 0 norm was 5 -> scaled to 10: [6, 8]; Row 1 norm was 2 -> scaled to 6: [0, 6]
        let expected = [6.0f32, 8.0, 0.0, 6.0];
        for (a, b) in vals.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-4, "expected {b}, got {a}");
        }
        Ok(())
    }
}
