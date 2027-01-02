mod calibrate;
mod dequant;
pub(crate) mod gptq;
pub(crate) mod quantize;
mod quantize_ops;
mod quantize_report;
pub(crate) mod svdquant;

pub use self::calibrate::{CalibrationDataset, HESSIAN_TILE, LayerCalibration};
pub use self::dequant::{
    FP4_E2M1_LUT, dequantize_mxfp8_f32, dequantize_nvfp4_f32, e8m0_to_f32, f32_to_e8m0_scale,
    f32_to_fp4_e2m1, f32_to_fp8_e4m3, fp8_e4m3_to_f32, from_blocked, to_blocked,
};
pub use self::gptq::{quantize_mxfp8_f32_calibrated, quantize_nvfp4_f32_calibrated};
pub use self::quantize::{
    KeepReason, LayerQuantMetrics, LayerQuantStatus, QuantFormat, QuantizeConfig, QuantizeProgress,
    QuantizeReport, quantize_safetensors_file, quantize_safetensors_file_with_calibration,
    quantize_safetensors_file_with_progress, tensor_block_index,
};
pub use self::quantize_ops::{
    Mxfp8QuantizedWeight, Nvfp4QuantizedWeight, ScaleCalibration, compute_weight_quant_metrics,
    quantize_mxfp8_f32, quantize_mxfp8_f32_with_calibration, quantize_nvfp4_f32,
    quantize_nvfp4_f32_with_calibration,
};
pub use self::svdquant::{SvdBranch, decompose_svd_alternating_nvfp4, decompose_svd_branch};

#[cfg(test)]
mod tests {
    use anyhow::Result;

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
        assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1e-6);
        assert!((fp8_e4m3_to_f32(0xB8) + 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(127) - 1.0).abs() < 1e-6);
        assert!((e8m0_to_f32(128) - 2.0).abs() < 1e-6);

        let w = vec![0x32u8; 16];
        let s = vec![0x38u8; 2];
        let vals = dequantize_nvfp4_f32(&w, &s, 0.5, 1, 32, false)?;
        assert!((vals[0] - 0.75).abs() < 1e-6);
        assert!((vals[1] - 0.50).abs() < 1e-6);

        let mw = vec![0x38u8; 32];
        let ms = vec![128u8; 1];
        let mvals = dequantize_mxfp8_f32(&mw, &ms, 1, 32, false)?;
        assert!((mvals[0] - 2.0).abs() < 1e-6);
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
                prop_assume!(b != 0x7F && b != 0xFF);
                let f = fp8_e4m3_to_f32(b);
                let back = f32_to_fp8_e4m3(f);
                let expected = if b == 0x80 { 0x00 } else { b };
                prop_assert_eq!(back, expected);
            }
        }
    }
}
