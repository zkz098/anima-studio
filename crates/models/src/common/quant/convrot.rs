use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device, DeviceLocation, Tensor};

fn is_power_of_four(size: usize) -> bool {
    size >= 4 && size.is_power_of_two() && size.trailing_zeros().is_multiple_of(2)
}

fn build_regular_hadamard_f32(size: usize) -> candle_core::Result<Vec<f32>> {
    if !is_power_of_four(size) {
        candle_core::bail!("ConvRot Hadamard size must be a power of four, got {size}");
    }
    let h4: [f32; 16] = [
        1.0, 1.0, 1.0, -1.0, //
        1.0, 1.0, -1.0, 1.0, //
        1.0, -1.0, 1.0, 1.0, //
        -1.0, 1.0, 1.0, 1.0, //
    ];
    let mut cur = h4.to_vec();
    let mut cur_n = 4usize;
    while cur_n < size {
        let next_n = cur_n * 4;
        let mut next = vec![0.0f32; next_n * next_n];
        for r in 0..cur_n {
            for c in 0..cur_n {
                let v = cur[r * cur_n + c];
                for hr in 0..4 {
                    for hc in 0..4 {
                        next[(r * 4 + hr) * next_n + (c * 4 + hc)] = v * h4[hr * 4 + hc];
                    }
                }
            }
        }
        cur = next;
        cur_n = next_n;
    }
    let inv_sqrt = 1.0f32 / (size as f32).sqrt();
    for v in &mut cur {
        *v *= inv_sqrt;
    }
    Ok(cur)
}

type HadamardCacheKey = (usize, DeviceLocation, DType);

pub fn get_regular_hadamard(
    size: usize,
    device: &Device,
    dtype: DType,
) -> candle_core::Result<Tensor> {
    static CACHE: OnceLock<Mutex<HashMap<HadamardCacheKey, Tensor>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (size, device.location(), dtype);
    if let Some(t) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(t.clone());
    }
    let data = build_regular_hadamard_f32(size)?;
    let t = Tensor::from_vec(data, (size, size), device)?.to_dtype(dtype)?;
    cache
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, t.clone());
    Ok(t)
}

/// Apply online ConvRot activation rotation: `x_rot = (x grouped) @ H_g`.
pub fn apply_convrot_activation(x: &Tensor, group_size: usize) -> candle_core::Result<Tensor> {
    if group_size == 0 {
        return Ok(x.clone());
    }
    let dims = x.dims();
    let k = dims[dims.len() - 1];
    if !k.is_multiple_of(group_size) {
        candle_core::bail!(
            "input feature dim {k} not divisible by ConvRot group_size {group_size}"
        );
    }
    let leading: usize = dims[..dims.len() - 1].iter().product();
    let n_groups = k / group_size;
    let h = get_regular_hadamard(group_size, x.device(), x.dtype())?;
    let x_g = x.reshape((leading * n_groups, group_size))?;
    let rot = x_g.matmul(&h)?;
    rot.reshape((leading, k))
}

/// Dequantize a raw `i8` matrix stored in `U8` (`[N, K]`) with per-row `F32` scale (`[N, 1]`).
pub fn dequant_int8_rowwise(
    weight_u8: &Tensor,
    scale_f32: &Tensor,
    out_dtype: DType,
) -> candle_core::Result<Tensor> {
    if weight_u8.device().is_cuda() && anima_cuda_ops::cuda_available() {
        let w = anima_cuda_ops::dequant_int8_rowwise_bf16(weight_u8, scale_f32)?;
        return if w.dtype() == out_dtype {
            Ok(w)
        } else {
            w.to_dtype(out_dtype)
        };
    }
    let (n, k) = weight_u8.dims2()?;
    let raw = weight_u8
        .to_device(&Device::Cpu)?
        .flatten_all()?
        .to_vec1::<u8>()?;
    let scale_vec = scale_f32
        .to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    if scale_vec.len() != n {
        candle_core::bail!(
            "int8 rowwise scale length mismatch: expected {n}, got {}",
            scale_vec.len()
        );
    }
    let mut out = vec![0.0f32; n * k];
    for (r, &s) in scale_vec.iter().enumerate().take(n) {
        let row_off = r * k;
        for c in 0..k {
            out[row_off + c] = (raw[row_off + c] as i8) as f32 * s;
        }
    }
    Tensor::from_vec(out, (n, k), weight_u8.device())?.to_dtype(out_dtype)
}

#[cfg(test)]
mod int8_convrot_tests {
    use super::*;
    use crate::common::LinearLayer;

    #[test]
    fn regular_hadamard_256_is_symmetric_orthogonal_and_convrot_matches_orig()
    -> candle_core::Result<()> {
        let dev = Device::Cpu;
        let h = get_regular_hadamard(256, &dev, DType::F32)?;
        let prod = h.matmul(&h.t()?)?;
        let eye = Tensor::eye(256, DType::F32, &dev)?;
        let ortho_err = (prod - eye)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(ortho_err < 1e-4, "H_256 orthogonality error: {ortho_err}");

        let n = 16usize;
        let k = 256usize;
        let m = 3usize;
        let w_orig = Tensor::randn(0.0f32, 1.0, (n, k), &dev)?;
        let x = Tensor::randn(0.0f32, 1.0, (m, k), &dev)?;
        let ref_out = x.matmul(&w_orig.t()?)?;

        let w_rot = w_orig.matmul(&h.t()?)?;
        let w_rot_vec = w_rot.flatten_all()?.to_vec1::<f32>()?;
        let mut q_bytes = vec![0u8; n * k];
        let mut scales = vec![0.0f32; n];
        for r in 0..n {
            let row = &w_rot_vec[r * k..(r + 1) * k];
            let amax = row.iter().fold(0.0f32, |acc, v| acc.max(v.abs()));
            let s = (amax / 127.0).max(1e-8);
            scales[r] = s;
            for c in 0..k {
                let q = (row[c] / s).round().clamp(-127.0, 127.0) as i8;
                q_bytes[r * k + c] = q as u8;
            }
        }
        let weight = Tensor::from_vec(q_bytes, (n, k), &dev)?;
        let scale = Tensor::from_vec(scales, (n, 1), &dev)?;
        let layer = LinearLayer::Int8Rowwise {
            weight,
            scale,
            convrot_groupsize: 256,
        };
        let got = layer.forward(&x)?;
        let diff = (&got - &ref_out)?.abs()?.mean_all()?.to_scalar::<f32>()?;
        let ref_rms = ref_out.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>()?;
        assert!(
            diff / ref_rms < 0.02,
            "convrot int8 relative error too large: diff={diff}, ref_rms={ref_rms}"
        );
        Ok(())
    }
}
