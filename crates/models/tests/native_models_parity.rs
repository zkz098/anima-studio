#![cfg(feature = "cuda")]

use anima_models::common::native::{
    NativeLinearLayer, NativeVaeConv2d, NativeVaeGroupNorm, default_cuda_ctx, import_candle_tensor,
};
use anima_models::common::{LinearLayer, VaeConv2d, VaeGroupNorm};
use anima_tensor::Tensor as ATensor;
use candle_core::{DType as CDType, Device as CDevice, Tensor as CTensor};
use candle_nn::Linear as CLinear;
use half::bf16;

fn det_bf16(n: usize, seed: usize, scale: f32, bias: f32) -> Vec<bf16> {
    (0..n)
        .map(|i| (((i * 29 + seed * 13 + 7) % 89) as f32 / 89.0 - 0.5) * scale + bias)
        .map(bf16::from_f32)
        .collect()
}

fn max_abs_diff_bf16(c: &CTensor, a: &ATensor) -> f32 {
    let cv = c
        .flatten_all()
        .expect("c flat")
        .to_vec1::<bf16>()
        .expect("c vec");
    let av = a.to_vec1::<bf16>().expect("a vec");
    assert_eq!(cv.len(), av.len());
    cv.iter()
        .zip(av.iter())
        .map(|(x, y)| (x.to_f32() - y.to_f32()).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn parity_native_linear_dense_and_int8() {
    let c_dev = CDevice::new_cuda(0).expect("candle cuda 0");
    let ctx = default_cuda_ctx().expect("anima ctx");

    let (m, k, n) = (16usize, 256usize, 64usize);
    let cx = CTensor::from_vec(det_bf16(m * k, 1, 1.0, 0.0), (m, k), &c_dev).expect("cx");
    let cw = CTensor::from_vec(det_bf16(n * k, 2, 0.5, 0.0), (n, k), &c_dev).expect("cw");
    let cb = CTensor::from_vec(det_bf16(n, 3, 0.2, 0.05), (n,), &c_dev).expect("cb");
    let ax = import_candle_tensor(&cx, &ctx).expect("ax");

    // Dense
    let c_dense = LinearLayer::Dense(CLinear::new(cw, Some(cb)));
    let a_dense = NativeLinearLayer::from_candle(&c_dense, &ctx).expect("a dense");
    let cy = c_dense.forward(&cx).expect("cy");
    let ay = a_dense.forward(&ax).expect("ay");
    assert!(
        max_abs_diff_bf16(&cy, &ay) <= 1e-2,
        "dense linear diff too large"
    );

    // Int8Rowwise (convrot_groupsize = 256)
    let w_u8: Vec<u8> = (0..(n * k)).map(|i| ((i * 19 + 5) % 256) as u8).collect();
    let scales: Vec<f32> = (0..n).map(|i| 0.005 + (i % 7) as f32 * 0.001).collect();
    let cw_u8 = CTensor::from_vec(w_u8, (n, k), &c_dev).expect("w_u8");
    let cs = CTensor::from_vec(scales, (n, 1), &c_dev).expect("scales");
    let c_i8 = LinearLayer::Int8Rowwise {
        weight: cw_u8,
        scale: cs,
        convrot_groupsize: 256,
    };
    let a_i8 = NativeLinearLayer::from_candle(&c_i8, &ctx).expect("a i8");
    let cy_i8 = c_i8.forward(&cx).expect("cy i8");
    let ay_i8 = a_i8.forward(&ax).expect("ay i8");
    assert_eq!(cy_i8.dtype(), CDType::BF16);
    assert_eq!(max_abs_diff_bf16(&cy_i8, &ay_i8), 0.0);
}

#[test]
fn parity_native_vae_nhwc_resnet_block() {
    let c_dev = CDevice::new_cuda(0).expect("candle cuda 0");
    let ctx = default_cuda_ctx().expect("anima ctx");
    let (b, h, w, c) = (1usize, 8usize, 8usize, 16usize);

    let cx =
        CTensor::from_vec(det_bf16(b * h * w * c, 10, 1.5, 0.0), (b, h, w, c), &c_dev).expect("cx");
    let cw1 =
        CTensor::from_vec(det_bf16(c * 9 * c, 11, 0.2, 0.0), (c, 3, 3, c), &c_dev).expect("cw1");
    let cb1 = CTensor::from_vec(det_bf16(c, 12, 0.2, 0.0), (c,), &c_dev).expect("cb1");
    let cw2 =
        CTensor::from_vec(det_bf16(c * 9 * c, 13, 0.2, 0.0), (c, 3, 3, c), &c_dev).expect("cw2");
    let cb2 = CTensor::from_vec(det_bf16(c, 14, 0.2, 0.0), (c,), &c_dev).expect("cb2");
    let gw = CTensor::from_vec(det_bf16(c, 15, 0.3, 1.0), (c,), &c_dev).expect("gw");
    let gb = CTensor::from_vec(det_bf16(c, 16, 0.2, 0.0), (c,), &c_dev).expect("gb");

    let c_gn1 = VaeGroupNorm::Nhwc {
        weight: gw.clone(),
        bias: gb.clone(),
        groups: 4,
        eps: 1e-6,
    };
    let c_gn2 = VaeGroupNorm::Nhwc {
        weight: gw,
        bias: gb,
        groups: 4,
        eps: 1e-6,
    };
    let c_conv1 = VaeConv2d::Nhwc {
        weight_nhwc: cw1,
        bias: Some(cb1),
        kh: 3,
        padding: 1,
    };
    let c_conv2 = VaeConv2d::Nhwc {
        weight_nhwc: cw2,
        bias: Some(cb2),
        kh: 3,
        padding: 1,
    };

    let a_gn1 = NativeVaeGroupNorm::from_candle(&c_gn1, &ctx).expect("a gn1");
    let a_gn2 = NativeVaeGroupNorm::from_candle(&c_gn2, &ctx).expect("a gn2");
    let a_conv1 = NativeVaeConv2d::from_candle(&c_conv1, &ctx).expect("a conv1");
    let a_conv2 = NativeVaeConv2d::from_candle(&c_conv2, &ctx).expect("a conv2");

    let ch = c_gn1.forward(&cx, true).expect("c gn1");
    let ch = c_conv1.forward(&ch, None).expect("c conv1");
    let ch = c_gn2.forward(&ch, true).expect("c gn2");
    let cy = c_conv2.forward(&ch, Some(&cx)).expect("c conv2");

    let ax = import_candle_tensor(&cx, &ctx).expect("ax");
    let ah = a_gn1.forward(&ax, true).expect("a gn1");
    let ah = a_conv1.forward(&ah, None).expect("a conv1");
    let ah = a_gn2.forward(&ah, true).expect("a gn2");
    let ay = a_conv2.forward(&ah, Some(&ax)).expect("a conv2");

    assert_eq!(max_abs_diff_bf16(&cy, &ay), 0.0);
}
