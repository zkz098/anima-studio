#![cfg(feature = "candle-interop")]

use std::sync::Arc;

use anima_cuda_ops::native;
use anima_tensor::{CudaContext, DType, Device, Tensor as ATensor};
use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
use half::bf16;

fn setup() -> (CDevice, Device, Arc<CudaContext>) {
    let c_dev = CDevice::new_cuda(0).expect("candle cuda 0");
    let a_dev = Device::new_cuda(0).expect("anima cuda 0");
    let ctx = Arc::clone(a_dev.cuda_context().expect("cuda ctx"));
    (c_dev, a_dev, ctx)
}

fn make_bf16_pair(
    vals: &[f32],
    shape: &[usize],
    c_dev: &CDevice,
    ctx: &Arc<CudaContext>,
) -> (CTensor, ATensor) {
    let bvals: Vec<bf16> = vals.iter().copied().map(bf16::from_f32).collect();
    let ct = CTensor::from_vec(bvals, shape, c_dev).expect("candle bf16");
    let at = ATensor::from_candle(&ct, Some(ctx)).expect("import bf16");
    (ct, at)
}

fn make_f32_pair(
    vals: &[f32],
    shape: &[usize],
    c_dev: &CDevice,
    ctx: &Arc<CudaContext>,
) -> (CTensor, ATensor) {
    let ct = CTensor::from_vec(vals.to_vec(), shape, c_dev).expect("candle f32");
    let at = ATensor::from_candle(&ct, Some(ctx)).expect("import f32");
    (ct, at)
}

fn max_abs_diff_bf16(c: &CTensor, a: &ATensor) -> f32 {
    let cv = c
        .flatten_all()
        .expect("c flat")
        .to_vec1::<bf16>()
        .expect("c vec");
    let av = a.to_vec1::<bf16>().expect("a vec");
    assert_eq!(cv.len(), av.len(), "element count mismatch");
    cv.iter()
        .zip(av.iter())
        .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        .fold(0.0f32, f32::max)
}

fn max_abs_diff_f32(c: &CTensor, a: &ATensor) -> f32 {
    let cv = c
        .flatten_all()
        .expect("c flat")
        .to_vec1::<f32>()
        .expect("c vec");
    let av = a.to_vec1::<f32>().expect("a vec");
    assert_eq!(cv.len(), av.len(), "element count mismatch");
    cv.iter()
        .zip(av.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn det_vec(n: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + 13) % 97) as f32 / 97.0 - 0.5) * scale + bias)
        .collect()
}

#[test]
fn parity_vae_nhwc_conv_and_groupnorm() {
    let (c_dev, _a_dev, ctx) = setup();
    let (b, h, w, c_in, c_out) = (1, 8, 8, 16, 16);
    let (cx, ax) = make_bf16_pair(
        &det_vec(b * h * w * c_in, 1.5, 0.0),
        &[b, h, w, c_in],
        &c_dev,
        &ctx,
    );
    let (cbias, abias) = make_bf16_pair(&det_vec(c_out, 0.5, 0.1), &[c_out], &c_dev, &ctx);
    let (cskip, askip) = make_bf16_pair(
        &det_vec(b * h * w * c_out, 0.8, 0.0),
        &[b, h, w, c_out],
        &c_dev,
        &ctx,
    );

    // 1x1 conv with bias & skip
    let (cw1, aw1) = make_bf16_pair(
        &det_vec(c_out * c_in, 0.5, 0.0),
        &[c_out, 1, 1, c_in],
        &c_dev,
        &ctx,
    );
    let cr1 = anima_cuda_ops::conv2d_nhwc_bf16(&cx, &cw1, Some(&cbias), Some(&cskip), 1, 0)
        .expect("c conv1");
    let ar1 =
        native::conv2d_nhwc_bf16(&ax, &aw1, Some(&abias), Some(&askip), 1, 0).expect("a conv1");
    assert_eq!(max_abs_diff_bf16(&cr1, &ar1), 0.0);

    // 3x3 conv with bias & skip
    let (cw3, aw3) = make_bf16_pair(
        &det_vec(c_out * 9 * c_in, 0.25, 0.0),
        &[c_out, 3, 3, c_in],
        &c_dev,
        &ctx,
    );
    let cr3 = anima_cuda_ops::conv2d_nhwc_bf16(&cx, &cw3, Some(&cbias), Some(&cskip), 3, 1)
        .expect("c conv3");
    let ar3 =
        native::conv2d_nhwc_bf16(&ax, &aw3, Some(&abias), Some(&askip), 3, 1).expect("a conv3");
    assert_eq!(max_abs_diff_bf16(&cr3, &ar3), 0.0);

    // GroupNorm with and without SiLU
    for apply_silu in [false, true] {
        let cr =
            anima_cuda_ops::fused_nhwc_groupnorm_bf16(&cx, &cbias, &cbias, 4, 1e-6, apply_silu)
                .expect("c gn");
        let ar = native::fused_nhwc_groupnorm_bf16(&ax, &abias, &abias, 4, 1e-6, apply_silu)
            .expect("a gn");
        assert_eq!(max_abs_diff_bf16(&cr, &ar), 0.0);
    }
}

#[test]
fn parity_dit_fused_and_norm() {
    let (c_dev, _a_dev, ctx) = setup();
    let (b, s, d) = (2, 16, 64);
    let (cx, ax) = make_bf16_pair(&det_vec(b * s * d, 2.0, 0.0), &[b, s, d], &c_dev, &ctx);
    let (cy, ay) = make_bf16_pair(&det_vec(b * s * d, 2.0, 0.1), &[b, s, d], &c_dev, &ctx);
    let (cw, aw) = make_bf16_pair(&det_vec(d, 0.5, 1.0), &[d], &c_dev, &ctx);
    let (cg, ag) = make_bf16_pair(&det_vec(b * d, 1.0, 0.0), &[b, d], &c_dev, &ctx);

    let cr_sw = anima_cuda_ops::fused_swiglu_bf16(&cx).expect("c swiglu");
    let ar_sw = native::fused_swiglu_bf16(&ax).expect("a swiglu");
    assert_eq!(max_abs_diff_bf16(&cr_sw, &ar_sw), 0.0);

    let cr_sws = anima_cuda_ops::fused_swiglu_split_bf16(&cx, &cy).expect("c swiglu split");
    let ar_sws = native::fused_swiglu_split_bf16(&ax, &ay).expect("a swiglu split");
    assert_eq!(max_abs_diff_bf16(&cr_sws, &ar_sws), 0.0);

    let cr_rms = anima_cuda_ops::fused_rmsnorm_bf16(&cx, &cw, 1e-6).expect("c rms");
    let ar_rms = native::fused_rmsnorm_bf16(&ax, &aw, 1e-6).expect("a rms");
    assert_eq!(max_abs_diff_bf16(&cr_rms, &ar_rms), 0.0);

    let cr_tg = anima_cuda_ops::fused_rmsnorm_tanh_gate_res_bf16(&cx, &cy, &cw, &cg, 1e-6)
        .expect("c tanh gate");
    let ar_tg =
        native::fused_rmsnorm_tanh_gate_res_bf16(&ax, &ay, &aw, &ag, 1e-6).expect("a tanh gate");
    assert_eq!(max_abs_diff_bf16(&cr_tg, &ar_tg), 0.0);

    // Interleaved RMSNorm + RoPE
    let (h, hd) = (2usize, 32usize);
    let (crw, arw) = make_bf16_pair(&det_vec(hd, 0.5, 1.0), &[hd], &c_dev, &ctx);
    let (ccos, acos) = make_f32_pair(&det_vec(s * (hd / 2), 1.0, 0.0), &[s, hd / 2], &c_dev, &ctx);
    let (csin, asin) = make_f32_pair(&det_vec(s * (hd / 2), 1.0, 0.0), &[s, hd / 2], &c_dev, &ctx);
    let cr_rr = anima_cuda_ops::fused_rmsnorm_rope_interleaved_bshd_bf16(
        &cx, &crw, &ccos, &csin, h, hd, d, 0, 1e-6,
    )
    .expect("c rope");
    let ar_rr = native::fused_rmsnorm_rope_interleaved_bshd_bf16(
        &ax, &arw, &acos, &asin, h, hd, d, 0, 1e-6,
    )
    .expect("a rope");
    assert_eq!(max_abs_diff_bf16(&cr_rr, &ar_rr), 0.0);
}

#[test]
fn parity_dequant_attn_and_sampler() {
    let (c_dev, a_dev, ctx) = setup();

    // dequant_int8_rowwise_bf16
    let (n, k) = (16usize, 64usize);
    let w_bytes: Vec<u8> = (0..(n * k)).map(|i| ((i * 29 + 7) % 256) as u8).collect();
    let cw = CTensor::from_vec(w_bytes, &[n, k], &c_dev).expect("c w");
    let aw = ATensor::from_candle(&cw, Some(&ctx)).expect("a w");
    let (cs, as_) = make_f32_pair(&det_vec(n, 0.05, 0.03), &[n], &c_dev, &ctx);
    let cr_dq = anima_cuda_ops::dequant_int8_rowwise_bf16(&cw, &cs).expect("c dq");
    let ar_dq = native::dequant_int8_rowwise_bf16(&aw, &as_).expect("a dq");
    assert_eq!(max_abs_diff_bf16(&cr_dq, &ar_dq), 0.0);

    // flash_attn_bf16
    let (b, h, sq, d) = (1usize, 4usize, 32usize, 64usize);
    let (cq, aq) = make_bf16_pair(
        &det_vec(b * h * sq * d, 1.0, 0.0),
        &[b, h, sq, d],
        &c_dev,
        &ctx,
    );
    let (ck, ak) = make_bf16_pair(
        &det_vec(b * h * sq * d, 1.0, 0.0),
        &[b, h, sq, d],
        &c_dev,
        &ctx,
    );
    let (cv, av) = make_bf16_pair(
        &det_vec(b * h * sq * d, 1.0, 0.0),
        &[b, h, sq, d],
        &c_dev,
        &ctx,
    );
    let scale = (d as f32).sqrt().recip();
    let cr_fa = anima_cuda_ops::flash_attn_bf16(&cq, &ck, &cv, scale, false).expect("c fa");
    let ar_fa = native::flash_attn_bf16(&aq, &ak, &av, scale, false).expect("a fa");
    assert!(max_abs_diff_bf16(&cr_fa, &ar_fa) <= 1e-3);

    // philox_randn_f32 + euler_step_f32_v
    let cr_rn = anima_cuda_ops::philox_randn_f32(&[1, 4, 8, 8], 1234, 7, &c_dev).expect("c randn");
    let ar_rn = native::philox_randn_f32(&[1, 4, 8, 8], 1234, 7, &a_dev).expect("a randn");
    assert_eq!(max_abs_diff_f32(&cr_rn, &ar_rn), 0.0);

    let (cx_s, ax_s) = make_f32_pair(&det_vec(256, 1.0, 0.0), &[256], &c_dev, &ctx);
    let (cv_s, av_s) = make_f32_pair(&det_vec(256, 1.0, 0.0), &[256], &c_dev, &ctx);
    let cx_owned = cx_s.copy().expect("c copy");
    let ax_owned = ATensor::zeros((256,), DType::F32, &a_dev).expect("a zeros");
    native::copy_tensor_inplace(&ax_owned, &ax_s).expect("copy in");
    anima_cuda_ops::euler_step_f32_v(&cx_owned, &cv_s, -0.125).expect("c euler");
    native::euler_step_f32_v(&ax_owned, &av_s, -0.125).expect("a euler");
    assert_eq!(cx_owned.dtype(), CDType::F32);
    assert_eq!(max_abs_diff_f32(&cx_owned, &ax_owned), 0.0);
}

#[test]
fn native_cuda_graph_capture_and_launch() {
    let (_c_dev, a_dev, ctx) = setup();
    let input_a = ATensor::from_slice(
        &det_vec(2 * 16 * 64, 2.0, 0.0)
            .into_iter()
            .map(bf16::from_f32)
            .collect::<Vec<_>>(),
        (2, 16, 64),
        &a_dev,
    )
    .expect("in a");
    let static_in = ATensor::zeros((2, 16, 64), DType::BF16, &a_dev).expect("static in");
    let static_out = ATensor::zeros((2, 16, 32), DType::BF16, &a_dev).expect("static out");

    let graph = native::capture_cuda_graph(&ctx, || {
        let y = native::fused_swiglu_bf16(&static_in)?;
        native::copy_tensor_inplace(&static_out, &y)
    })
    .expect("capture graph");

    native::copy_tensor_inplace(&static_in, &input_a).expect("seed input");
    native::launch_cuda_graph(&ctx, &graph).expect("launch graph");
    ctx.sync_compute().expect("sync");

    let eager = native::fused_swiglu_bf16(&input_a).expect("eager");
    assert_eq!(
        static_out.to_vec1::<bf16>().expect("graph out"),
        eager.to_vec1::<bf16>().expect("eager out")
    );
}
