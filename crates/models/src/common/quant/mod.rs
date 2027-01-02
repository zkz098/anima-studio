mod calibrate;
mod convrot;
mod dequant;
pub(crate) mod gptq;
mod linear;
mod loader;
mod lora;
mod lora_bypass;
mod lycoris;
pub(crate) mod quantize;
#[cfg(feature = "cuda")]
mod quantize_gpu;
mod quantize_ops;
mod quantize_report;
pub(crate) mod svdquant;

use candle_core::{DType, Device, Tensor};

pub use self::calibrate::{CalibrationDataset, HESSIAN_TILE, LayerCalibration};
pub use self::convrot::{apply_convrot_activation, dequant_int8_rowwise, get_regular_hadamard};
pub use self::dequant::{
    FP4_E2M1_LUT, dequantize_mxfp8, dequantize_nvfp4, e8m0_to_f32, f32_to_e8m0_scale,
    f32_to_fp4_e2m1, f32_to_fp8_e4m3, fp8_e4m3_to_f32, from_blocked, to_blocked, view_to_tensor,
};
pub use self::gptq::{quantize_mxfp8_f32_calibrated, quantize_nvfp4_f32_calibrated};
pub use self::linear::{LinearLayer, NativeQuantWeights};
pub use self::loader::{
    load_native_blackwell_weights, load_native_blackwell_weights_ex,
    load_native_blackwell_weights_filtered, load_native_blackwell_weights_filtered_ex,
    tensor_block_index,
};
pub use self::lora::{
    apply_lora_patches, apply_text_encoder_lora_patches, load_native_blackwell_weights_with_lora,
    load_native_blackwell_weights_with_lora_ex, load_safetensors_with_quant_and_lora,
};
pub use self::lora_bypass::{LoraAdapterEntry, LoraBypass, LoraSigmaGuard, set_active_lora_sigma};
pub use self::quantize::{
    KeepReason, LayerQuantMetrics, LayerQuantStatus, QuantFormat, QuantizeConfig, QuantizeProgress,
    QuantizeReport, quantize_safetensors_file, quantize_safetensors_file_with_calibration,
    quantize_safetensors_file_with_progress,
};
#[cfg(feature = "cuda")]
pub use self::quantize_gpu::{quantize_mxfp8_f32_gpu, quantize_nvfp4_f32_gpu};
pub use self::quantize_ops::{
    Mxfp8QuantizedWeight, Nvfp4QuantizedWeight, ScaleCalibration, compute_weight_quant_metrics,
    quantize_mxfp8_f32, quantize_mxfp8_f32_with_calibration, quantize_nvfp4_f32,
    quantize_nvfp4_f32_with_calibration,
};
pub use self::svdquant::{SvdBranch, decompose_svd_alternating_nvfp4, decompose_svd_branch};

/// Slab layout metadata for zero-copy typed GPU ping-pong streaming of offloaded DiT blocks.
#[derive(Debug, Clone)]
pub struct SlabSliceDesc {
    pub elem_offset: usize,
    pub elem_count: usize,
    pub shape: Vec<usize>,
}

/// CPU-side builder that packs all `U8` and `BF16` tensors of a DiT block into
/// two 256-byte-aligned contiguous slabs (enabling 2 large DMA copies per block).
pub struct BlockSlabBuilder {
    u8_data: Vec<u8>,
    bf16_data: Vec<u16>,
}

impl BlockSlabBuilder {
    pub fn new() -> Self {
        Self {
            u8_data: Vec::new(),
            bf16_data: Vec::new(),
        }
    }

    pub fn push_u8(&mut self, t: &Tensor) -> candle_core::Result<Option<SlabSliceDesc>> {
        if !t.device().is_cpu() || t.dtype() != DType::U8 || !t.is_contiguous() {
            return Ok(None);
        }
        let n = t.elem_count();
        let align = 256usize;
        let pad = (align - (self.u8_data.len() % align)) % align;
        self.u8_data.resize(self.u8_data.len() + pad, 0u8);
        let elem_offset = self.u8_data.len();
        let raw = t.flatten_all()?.to_vec1::<u8>()?;
        self.u8_data.extend_from_slice(&raw);
        Ok(Some(SlabSliceDesc {
            elem_offset,
            elem_count: n,
            shape: t.dims().to_vec(),
        }))
    }

    pub fn push_bf16(&mut self, t: &Tensor) -> candle_core::Result<Option<SlabSliceDesc>> {
        if !t.device().is_cpu() || t.dtype() != DType::BF16 || !t.is_contiguous() {
            return Ok(None);
        }
        let n = t.elem_count();
        // 128 BF16 elems = 256 bytes alignment
        let align = 128usize;
        let pad = (align - (self.bf16_data.len() % align)) % align;
        self.bf16_data.resize(self.bf16_data.len() + pad, 0u16);
        let elem_offset = self.bf16_data.len();
        let (storage, layout) = t.storage_and_layout();
        let candle_core::Storage::Cpu(candle_core::CpuStorage::BF16(v)) = &*storage else {
            return Ok(None);
        };
        let off = layout.start_offset();
        let slice = &v[off..off + n];
        // SAFETY: `half::bf16` is `#[repr(transparent)]` over `u16` (2 bytes, identical layout).
        let bits = unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u16, n) };
        self.bf16_data.extend_from_slice(bits);
        Ok(Some(SlabSliceDesc {
            elem_offset,
            elem_count: n,
            shape: t.dims().to_vec(),
        }))
    }

    pub fn finish(self) -> candle_core::Result<(Tensor, Tensor)> {
        let u8_len = self.u8_data.len();
        let u8_t = if u8_len == 0 {
            Tensor::zeros((0,), DType::U8, &Device::Cpu)?
        } else {
            Tensor::from_vec(self.u8_data, (u8_len,), &Device::Cpu)?
        };
        let bf16_len = self.bf16_data.len();
        let bf16_t = if bf16_len == 0 {
            Tensor::zeros((0,), DType::BF16, &Device::Cpu)?
        } else {
            // SAFETY: `bf16_data` contains valid raw little-endian BF16 bit patterns matching `DType::BF16`.
            let raw_bytes = unsafe {
                std::slice::from_raw_parts(self.bf16_data.as_ptr() as *const u8, bf16_len * 2)
            };
            Tensor::from_raw_buffer(raw_bytes, DType::BF16, &[bf16_len], &Device::Cpu)?
        };
        Ok((u8_t, bf16_t))
    }
}

impl Default for BlockSlabBuilder {
    fn default() -> Self {
        Self::new()
    }
}

pub fn slab_view(slab: &Tensor, desc: &SlabSliceDesc) -> candle_core::Result<Tensor> {
    slab.narrow(0, desc.elem_offset, desc.elem_count)?
        .reshape(desc.shape.as_slice())
}

#[derive(Debug, Clone)]
pub enum LoraBypassLayout {
    Dense {
        down_t: SlabSliceDesc,
        up_t: SlabSliceDesc,
    },
    BlockDiag3 {
        parts: Box<[Option<(SlabSliceDesc, SlabSliceDesc)>; 3]>,
        out_slice_dim: usize,
    },
}

#[derive(Debug, Clone)]
pub enum LinearLayerLayout {
    Dense {
        weight: SlabSliceDesc,
        bias: Option<SlabSliceDesc>,
    },
    Mxfp8 {
        weight: SlabSliceDesc,
        scale: SlabSliceDesc,
    },
    Nvfp4 {
        weight: SlabSliceDesc,
        scale: SlabSliceDesc,
        scale_2: f32,
    },
    Bypass {
        base: Box<LinearLayerLayout>,
        lora: LoraBypassLayout,
    },
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use candle_nn::Linear;

    use super::*;

    #[test]
    fn from_blocked_roundtrip_padded_and_aligned() -> Result<()> {
        for &(rows, cols) in &[(128, 4), (256, 8), (130, 6)] {
            let input: Vec<u8> = (0..(rows * cols)).map(|i| (i % 251) as u8).collect();
            let blocked = to_blocked(&input, rows, cols);
            let recovered = from_blocked(&blocked, rows, cols)?;
            assert_eq!(recovered, input);
        }
        Ok(())
    }

    #[test]
    fn fp8_and_e8m0_and_nvfp4_sanity() -> Result<()> {
        // 1.0 in E4M3FN: exp=7 (0b0111), mant=0 => 0x38
        assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1e-6);
        assert!((fp8_e4m3_to_f32(0xB8) + 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(127) - 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(128) - 2.0).abs() < 1e-6);

        // NVFP4: byte 0x32 -> high=3 (1.5), low=2 (1.0)
        let w = vec![0x32u8; 16]; // 1 row x 32 cols
        let s = vec![0x38u8; 2]; // scale = 1.0 for both groups of 16
        let t = dequantize_nvfp4(&w, &s, 0.5, 1, 32, false, &Device::Cpu, DType::F32)?;
        let vals = t.flatten_all()?.to_vec1::<f32>()?;
        assert!((vals[0] - 0.75).abs() < 1e-6);
        assert!((vals[1] - 0.50).abs() < 1e-6);

        // MXFP8: 1 row x 32 cols, all 1.0 with scale 2.0 (128)
        let mw = vec![0x38u8; 32];
        let ms = vec![128u8; 1];
        let mt = dequantize_mxfp8(&mw, &ms, 1, 32, false, &Device::Cpu, DType::F32)?;
        let mvals = mt.flatten_all()?.to_vec1::<f32>()?;
        assert!((mvals[0] - 2.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn lora_bypass_and_fuse_three_accuracy() -> Result<()> {
        let dev = Device::Cpu;
        let (in_d, out_d, rank) = (16usize, 8usize, 4usize);
        let x = Tensor::randn(0.0f32, 0.5, (2, 3, in_d), &dev)?;

        let make_bypass = |seed_off: f32| -> Result<(LinearLayer, Tensor, Tensor, Tensor, f64)> {
            let w = (Tensor::randn(0.0f32, 0.2, (out_d, in_d), &dev)? + seed_off as f64)?;
            let down = Tensor::randn(0.0f32, 0.3, (rank, in_d), &dev)?;
            let up = Tensor::randn(0.0f32, 0.3, (out_d, rank), &dev)?;
            let scale = 0.75f64;
            let down_t = down.transpose(0, 1)?.contiguous()?;
            let up_t = ((&up * scale)?).transpose(0, 1)?.contiguous()?;
            let layer = LinearLayer::Bypass {
                base: Box::new(LinearLayer::Dense(Linear::new(w.clone(), None))),
                lora: LoraBypass::Dense {
                    down_t,
                    up_t,
                    entries: Vec::new(),
                },
            };
            Ok((layer, w, down, up, scale))
        };

        let (la, wa, da, ua, sa) = make_bypass(0.0)?;
        let (lb, wb, db, ub, sb) = make_bypass(0.1)?;
        let (lc, wc, dc, uc, sc) = make_bypass(-0.1)?;

        // Single bypass forward check
        let ref_a = (x.reshape((6, in_d))?.matmul(&wa.transpose(0, 1)?)?
            + (x.reshape((6, in_d))?
                .matmul(&da.transpose(0, 1)?)?
                .matmul(&ua.transpose(0, 1)?)?
                * sa)?)?
            .reshape((2, 3, out_d))?;
        let got_a = la.forward(&x)?;
        let err_a = (&got_a - &ref_a)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err_a < 1e-4, "single bypass max_err={err_a}");

        // Fused QKV bypass check
        let fused = LinearLayer::fuse_three(&la, &lb, &lc)?.expect("expected fused bypass");
        let got_f = fused.forward(&x)?;
        let ref_b = (x.reshape((6, in_d))?.matmul(&wb.transpose(0, 1)?)?
            + (x.reshape((6, in_d))?
                .matmul(&db.transpose(0, 1)?)?
                .matmul(&ub.transpose(0, 1)?)?
                * sb)?)?
            .reshape((2, 3, out_d))?;
        let ref_c = (x.reshape((6, in_d))?.matmul(&wc.transpose(0, 1)?)?
            + (x.reshape((6, in_d))?
                .matmul(&dc.transpose(0, 1)?)?
                .matmul(&uc.transpose(0, 1)?)?
                * sc)?)?
            .reshape((2, 3, out_d))?;
        let ref_f = Tensor::cat(&[&ref_a, &ref_b, &ref_c], 2)?;
        let err_f = (&got_f - &ref_f)?.abs()?.max_all()?.to_scalar::<f32>()?;
        assert!(err_f < 1e-4, "fused QKV bypass max_err={err_f}");
        assert!(fused.estimated_bytes() > 0);
        Ok(())
    }

    mod prop_tests {
        use super::*;
        use proptest::prelude::*;

        proptest! {
            #[test]
            fn from_blocked_inverts_to_blocked(
                rows in 1usize..=260,
                cols in 1usize..=16,
                seed in any::<u8>(),
            ) {
                let input: Vec<u8> = (0..(rows * cols))
                    .map(|i| ((i as u64).wrapping_mul(37).wrapping_add(seed as u64) & 0xFF) as u8)
                    .collect();
                let blocked = to_blocked(&input, rows, cols);
                let recovered = from_blocked(&blocked, rows, cols).expect("from_blocked failed");
                prop_assert_eq!(recovered, input);
            }

            #[test]
            fn fp8_e4m3_roundtrip_all_non_nan(b in 0u8..=255u8) {
                // 0x7F and 0xFF are NaN encodings in E4M3FN.
                prop_assume!(b != 0x7F && b != 0xFF);
                let f = fp8_e4m3_to_f32(b);
                let back = f32_to_fp8_e4m3(f);
                // -0.0 (0x80) canonicalizes to +0.0 (0x00).
                let expected = if b == 0x80 { 0x00 } else { b };
                prop_assert_eq!(back, expected);
            }

            #[test]
            fn block_slab_builder_alignment_and_roundtrip(
                u8_lens in prop::collection::vec(1usize..=300, 0..6),
                bf16_lens in prop::collection::vec(1usize..=160, 0..6),
            ) {
                let mut builder = BlockSlabBuilder::new();
                let mut u8_items = Vec::new();
                for (idx, len) in u8_lens.into_iter().enumerate() {
                    let data: Vec<u8> = (0..len).map(|i| ((i + idx * 13) & 0xFF) as u8).collect();
                    let t = Tensor::from_vec(data.clone(), (len,), &Device::Cpu)
                        .expect("u8 tensor creation failed");
                    let desc = builder
                        .push_u8(&t)
                        .expect("push_u8 failed")
                        .expect("cpu u8 contiguous tensor must return desc");
                    prop_assert_eq!(desc.elem_offset % 256, 0);
                    u8_items.push((desc, data));
                }

                let mut bf16_items = Vec::new();
                for (idx, len) in bf16_lens.into_iter().enumerate() {
                    let data: Vec<f32> = (0..len).map(|i| ((i + idx) as f32) * 0.25).collect();
                    let t = Tensor::from_vec(data, (len,), &Device::Cpu)
                        .expect("f32 tensor creation failed")
                        .to_dtype(DType::BF16)
                        .expect("bf16 cast failed");
                    let expected: Vec<u32> = t
                        .to_dtype(DType::F32)
                        .expect("f32 cast failed")
                        .to_vec1::<f32>()
                        .expect("f32 vec failed")
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    let desc = builder
                        .push_bf16(&t)
                        .expect("push_bf16 failed")
                        .expect("cpu bf16 contiguous tensor must return desc");
                    prop_assert_eq!(desc.elem_offset % 128, 0);
                    bf16_items.push((desc, expected));
                }

                let (u8_slab, bf16_slab) = builder.finish().expect("finish failed");
                for (desc, expected) in u8_items {
                    let got = slab_view(&u8_slab, &desc)
                        .expect("u8 slab_view failed")
                        .to_vec1::<u8>()
                        .expect("u8 to_vec1 failed");
                    prop_assert_eq!(got, expected);
                }
                for (desc, expected) in bf16_items {
                    let got: Vec<u32> = slab_view(&bf16_slab, &desc)
                        .expect("bf16 slab_view failed")
                        .to_dtype(DType::F32)
                        .expect("f32 cast failed")
                        .to_vec1::<f32>()
                        .expect("f32 vec failed")
                        .into_iter()
                        .map(f32::to_bits)
                        .collect();
                    prop_assert_eq!(got, expected);
                }
            }
        }
    }
}
