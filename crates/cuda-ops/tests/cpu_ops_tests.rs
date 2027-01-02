use anima_cuda_ops::native::*;
use anima_tensor::{DType, Device, Tensor};
use half::bf16;

fn det(n: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 37 + 13) % 97) as f32 / 97.0 - 0.5) * scale + bias)
        .collect()
}

fn mk_bf16(vals: &[f32], shape: &[usize], dev: &Device) -> Tensor {
    Tensor::from_slice(vals, shape, dev)
        .expect("from_slice")
        .to_dtype(DType::BF16)
        .expect("bf16")
}

fn mk_f32(vals: &[f32], shape: &[usize], dev: &Device) -> Tensor {
    Tensor::from_slice(vals, shape, dev).expect("from_slice")
}

fn to_f32(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .expect("d2h")
        .to_dtype(DType::F32)
        .expect("f32")
        .to_vec1::<f32>()
        .expect("vec1")
}

fn assert_all_finite(vals: &[f32], label: &str) {
    assert!(
        vals.iter().all(|v| v.is_finite()),
        "{label} produced non-finite values"
    );
}

#[test]
fn cpu_attention_bhsd_bshd_gqa_causal_strided() {
    let dev = Device::Cpu;
    let (b, sq, sk, h, h_k, d) = (2usize, 70usize, 72usize, 4usize, 2usize, 64usize);
    // BHSD FlashAttention (causal & non-causal)
    let q_bhsd = mk_bf16(&det(b * h * sq * d, 0.8, 0.0), &[b, h, sq, d], &dev);
    let k_bhsd = mk_bf16(&det(b * h * sk * d, 0.8, 0.0), &[b, h, sk, d], &dev);
    let v_bhsd = mk_bf16(&det(b * h * sk * d, 0.8, 0.0), &[b, h, sk, d], &dev);
    let out_nc = flash_attn_bf16(&q_bhsd, &k_bhsd, &v_bhsd, (d as f32).sqrt().recip(), false)
        .expect("flash nc");
    let out_c = flash_attn_bf16(&q_bhsd, &k_bhsd, &v_bhsd, (d as f32).sqrt().recip(), true)
        .expect("flash c");
    assert_eq!(out_nc.dims(), &[b, h, sq, d]);
    assert_all_finite(&to_f32(&out_nc), "flash_nc");
    assert_all_finite(&to_f32(&out_c), "flash_c");

    // BSHD GQA + strided V
    let q = mk_bf16(&det(b * sq * h * d, 0.8, 0.0), &[b, sq, h, d], &dev);
    let k = mk_bf16(&det(b * sk * h_k * d, 0.8, 0.0), &[b, sk, h_k, d], &dev);
    let v_col_off = 32usize;
    let v_row_stride = v_col_off + h_k * d + 16;
    let v_packed = mk_bf16(
        &det(b * sk * v_row_stride, 0.8, 0.0),
        &[b, sk, v_row_stride],
        &dev,
    );
    let v_dense = v_packed
        .narrow(2, v_col_off, h_k * d)
        .expect("narrow")
        .contiguous()
        .expect("contig")
        .reshape((b, sk, h_k, d))
        .expect("reshape");
    let out_auto =
        attn_bshd_auto(&q, &k, &v_dense, (d as f32).sqrt().recip(), false).expect("auto");
    let out_strided = attn_bshd_strided_v_auto(
        &q,
        &k,
        &v_packed,
        v_row_stride,
        v_col_off,
        (d as f32).sqrt().recip(),
        false,
    )
    .expect("strided");
    assert_eq!(out_auto.dims(), &[b, sq, h, d]);
    assert_eq!(to_f32(&out_auto), to_f32(&out_strided));

    // Packed QKV RMSNorm + RoPE + BSHD attention
    let (s, qkv_d) = (8usize, 3 * h * d);
    let qkv = mk_bf16(&det(b * s * qkv_d, 0.8, 0.0), &[b, s, qkv_d], &dev);
    let qnw = mk_bf16(&det(d, 0.3, 1.0), &[d], &dev);
    let knw = mk_bf16(&det(d, 0.3, 1.0), &[d], &dev);
    let cos = mk_bf16(&det(s * d, 0.5, 0.7), &[s, d], &dev);
    let sin = mk_bf16(&det(s * d, 0.5, 0.0), &[s, d], &dev);
    let qo = sage2pp_qkv_rope_bshd_bf16(&qkv, &qnw, &knw, &cos, &sin, h, d, 1e-6, 0.125)
        .expect("qkv_rope");
    assert_eq!(qo.dims(), &[b, s, h, d]);
    assert_all_finite(&to_f32(&qo), "qkv_rope");
}

#[test]
fn cpu_norm_gate_and_dit_fused_smoke() {
    let dev = Device::Cpu;
    let (b, s, h, d) = (2usize, 6usize, 4usize, 16usize);
    let x = mk_bf16(&det(b * s * d, 2.0, 0.1), &[b, s, d], &dev);
    let y = mk_bf16(&det(b * s * d, 2.0, -0.1), &[b, s, d], &dev);
    let w = mk_bf16(&det(d, 0.4, 1.0), &[d], &dev);
    let sc = mk_bf16(&det(b * d, 0.3, 0.0), &[b, d], &dev);
    let sh = mk_bf16(&det(b * d, 0.3, 0.0), &[b, d], &dev);
    let gate = mk_bf16(&det(b * d, 0.5, 0.2), &[b, d], &dev);
    let mod_p = mk_bf16(&det(b * 3 * d, 0.3, 0.0), &[b, 3 * d], &dev);
    let mod_n = mk_bf16(&det(b * 2 * d, 0.3, 0.0), &[b, 2 * d], &dev);

    assert_all_finite(
        &to_f32(&fused_rmsnorm_bf16(&x, &w, 1e-6).unwrap()),
        "rmsnorm",
    );
    assert_all_finite(
        &to_f32(&fused_adaln_layernorm_bf16(&x, &sc, &sh, 1e-6).unwrap()),
        "adaln",
    );
    assert_all_finite(
        &to_f32(&fused_residual_gate_bf16(&x, &y, &gate).unwrap()),
        "res_gate",
    );
    assert_all_finite(
        &to_f32(&fused_modulated_rmsnorm_bf16(&x, &w, Some(&sc), Some(&sh), 1e-6).unwrap()),
        "mod_rmsnorm",
    );
    assert_all_finite(
        &to_f32(&moss_residual_gate_bf16(&x, &y, &gate).unwrap()),
        "moss_res_gate",
    );
    assert_all_finite(
        &to_f32(&fused_adaln_layernorm_packed_bf16(&x, &mod_p, 1e-6).unwrap()),
        "adaln_packed",
    );
    assert_all_finite(
        &to_f32(&fused_residual_gate_packed_bf16(&x, &y, &mod_p).unwrap()),
        "res_gate_packed",
    );
    let (ox, on) = residual_gate_adaln_layernorm_packed_bf16(&x, &y, &mod_p, &mod_n, 1e-6).unwrap();
    assert_all_finite(&to_f32(&ox), "rg_adaln_ox");
    assert_all_finite(&to_f32(&on), "rg_adaln_on");

    // RoPE variants
    let x4 = mk_bf16(&det(b * s * h * d, 1.5, 0.0), &[b, s, h, d], &dev);
    let cos_bf = mk_bf16(&det(s * d, 0.5, 0.5), &[s, d], &dev);
    let sin_bf = mk_bf16(&det(s * d, 0.5, 0.0), &[s, d], &dev);
    assert_all_finite(
        &to_f32(&fused_rope_3d_bshd_bf16(&x4, &cos_bf, &sin_bf).unwrap()),
        "rope3d",
    );
    let x_packed = mk_bf16(&det(b * s * (h * d), 1.5, 0.0), &[b, s, h * d], &dev);
    assert_all_finite(
        &to_f32(
            &fused_rmsnorm_rope_3d_bshd_bf16(&x_packed, &w, &cos_bf, &sin_bf, h, d, h * d, 0, 1e-6)
                .unwrap(),
        ),
        "rmsnorm_rope3d",
    );
    let cos_h = mk_f32(&det(s * (d / 2), 0.5, 0.5), &[s, d / 2], &dev);
    let sin_h = mk_f32(&det(s * (d / 2), 0.5, 0.0), &[s, d / 2], &dev);
    assert_all_finite(
        &to_f32(
            &fused_rmsnorm_rope_split_half_bshd_bf16(
                &x_packed,
                &w,
                &cos_h,
                &sin_h,
                h,
                d,
                h * d,
                0,
                1e-6,
            )
            .unwrap(),
        ),
        "rmsnorm_rope_sh",
    );
    assert_all_finite(
        &to_f32(
            &fused_rmsnorm_rope_interleaved_bshd_bf16(
                &x_packed,
                &w,
                &cos_h,
                &sin_h,
                h,
                d,
                h * d,
                0,
                1e-6,
            )
            .unwrap(),
        ),
        "rmsnorm_rope_il",
    );
    assert_all_finite(
        &to_f32(&fused_rmsnorm_tanh_gate_res_bf16(&x, &y, &w, &gate, 1e-6).unwrap()),
        "tanh_gate_res",
    );

    // Activations
    let ug = mk_bf16(&det(b * s * 2 * d, 2.0, 0.0), &[b, s, 2 * d], &dev);
    assert_all_finite(&to_f32(&fused_situ_bf16(&ug).unwrap()), "situ");
    assert_all_finite(&to_f32(&fused_swiglu_bf16(&ug).unwrap()), "swiglu");
    assert_all_finite(
        &to_f32(&fused_swiglu_split_bf16(&x, &y).unwrap()),
        "swiglu_split",
    );

    // INT8 rowwise dequant
    let wi8 = Tensor::from_slice(&[1i8, -2, 3, -4, 5, -6], (2, 3), &dev).unwrap();
    let ws = Tensor::from_slice(&[0.5f32, 0.25f32], (2,), &dev).unwrap();
    let dq = to_f32(&dequant_int8_rowwise_bf16(&wi8, &ws).unwrap());
    assert_eq!(dq, vec![0.5, -1.0, 1.5, -1.0, 1.25, -1.5]);
}

#[test]
fn cpu_vae_nhwc_sampler_and_runtime() {
    let dev = Device::Cpu;
    let (b, h, w, cin, cout) = (2usize, 4usize, 5usize, 8usize, 6usize);
    let x = mk_bf16(&det(b * h * w * cin, 1.0, 0.0), &[b, h, w, cin], &dev);
    let bias = mk_bf16(&det(cout, 0.2, 0.1), &[cout], &dev);
    let skip = mk_bf16(&det(b * h * w * cout, 0.5, 0.0), &[b, h, w, cout], &dev);

    let w1 = mk_bf16(&det(cout * cin, 0.5, 0.0), &[cout, 1, 1, cin], &dev);
    let y1 = conv2d_nhwc_bf16(&x, &w1, Some(&bias), Some(&skip), 1, 0).expect("conv1x1");
    assert_eq!(y1.dims(), &[b, h, w, cout]);
    assert_all_finite(&to_f32(&y1), "conv1x1");

    let w3 = mk_bf16(&det(cout * 9 * cin, 0.3, 0.0), &[cout, 3, 3, cin], &dev);
    let y3 = conv2d_nhwc_bf16(&x, &w3, Some(&bias), None, 3, 1).expect("conv3x3");
    assert_eq!(y3.dims(), &[b, h, w, cout]);
    assert_all_finite(&to_f32(&y3), "conv3x3");

    let gw = mk_bf16(&det(cin, 0.3, 1.0), &[cin], &dev);
    let gb = mk_bf16(&det(cin, 0.1, 0.0), &[cin], &dev);
    let gn = fused_nhwc_groupnorm_bf16(&x, &gw, &gb, 2, 1e-5, true).expect("nhwc gn");
    assert_all_finite(&to_f32(&gn), "nhwc_gn");
    let rn = fused_nhwc_rmsnorm_bf16(&x, &gw, true).expect("nhwc rms");
    assert_all_finite(&to_f32(&rn), "nhwc_rms");

    // Sampler + Runtime
    let z = philox_randn_f32(&[1, 16, 4, 4], 42, 0, &dev).expect("philox");
    assert_eq!(z.dims(), &[1, 16, 4, 4]);
    assert_all_finite(&to_f32(&z), "philox");

    let x_lat = z.clone();
    let v_f32 = mk_f32(&det(256, 1.0, 0.0), &[1, 16, 4, 4], &dev);
    euler_step_f32_v(&x_lat, &v_f32, -0.1).expect("euler");
    let prev = Tensor::zeros((1, 16, 4, 4), DType::F32, &dev).unwrap();
    dpmpp2m_step_f32_v(&x_lat, &v_f32, &prev, false, 0.8, 0.9, 0.5).expect("dpm1");
    dpmpp2m_step_f32_v(&x_lat, &v_f32, &prev, true, 0.7, 0.85, 0.5).expect("dpm2");

    let v_bf = mk_bf16(&det(512, 1.0, 0.0), &[2, 16, 4, 4], &dev);
    cfg_euler_step_f32(&x_lat, &v_bf, 2, 4.5, -0.05).expect("cfg_euler");
    cfg_dpmpp2m_step_f32(&x_lat, &v_bf, &prev, true, 2, 4.5, 0.6, 0.8, 0.4).expect("cfg_dpm");

    let dst_f = Tensor::zeros((8,), DType::F32, &dev).unwrap();
    fill_scalar_f32(&dst_f, 3.25).expect("fill_f32");
    assert_eq!(dst_f.to_vec1::<f32>().unwrap(), vec![3.25; 8]);
    let dst_bf = Tensor::zeros((8,), DType::BF16, &dev).unwrap();
    fill_scalar_bf16(&dst_bf, -1.5).expect("fill_bf16");
    assert_eq!(to_f32(&dst_bf), vec![-1.5; 8]);
    copy_f32_to_bf16(&dst_bf, &dst_f).expect("copy_f32_to_bf16");
    assert_eq!(to_f32(&dst_bf), vec![3.25; 8]);
    let dst_f2 = Tensor::zeros((8,), DType::F32, &dev).unwrap();
    copy_tensor_inplace(&dst_f2, &dst_f).expect("copy_inplace");
    assert_eq!(dst_f2.to_vec1::<f32>().unwrap(), vec![3.25; 8]);
    let _ = bf16::from_f32(1.0);
}

#[cfg(feature = "cuda")]
#[test]
fn cpu_vs_cuda_fused_ops_parity() {
    let cpu = Device::Cpu;
    let cuda = Device::new_cuda(0).expect("cuda 0");

    let check_bf16 = |name: &str, c: &Tensor, g: &Tensor| {
        let vc = to_f32(c);
        let vg = to_f32(g);
        assert_eq!(vc.len(), vg.len(), "{name} len mismatch");
        for (i, (&a, &b)) in vc.iter().zip(vg.iter()).enumerate() {
            let diff = (a - b).abs();
            let limit = 2e-2 + 2e-2 * b.abs();
            assert!(
                diff <= limit,
                "{name} idx={i}: cpu={a} cuda={b} diff={diff} > limit={limit}"
            );
        }
    };

    let (b, s, h, d) = (2usize, 8usize, 4usize, 16usize);
    let xv = det(b * s * d, 2.0, 0.1);
    let yv = det(b * s * d, 2.0, -0.1);
    let wv = det(d, 0.4, 1.0);
    let scv = det(b * d, 0.3, 0.0);
    let shv = det(b * d, 0.3, 0.0);
    let gv = det(b * d, 0.5, 0.2);
    let mpv = det(b * 3 * d, 0.3, 0.0);
    let mnv = det(b * 2 * d, 0.3, 0.0);

    let (xc, xg) = (
        mk_bf16(&xv, &[b, s, d], &cpu),
        mk_bf16(&xv, &[b, s, d], &cuda),
    );
    let (yc, yg) = (
        mk_bf16(&yv, &[b, s, d], &cpu),
        mk_bf16(&yv, &[b, s, d], &cuda),
    );
    let (wc, wg) = (mk_bf16(&wv, &[d], &cpu), mk_bf16(&wv, &[d], &cuda));
    let (scc, scg) = (mk_bf16(&scv, &[b, d], &cpu), mk_bf16(&scv, &[b, d], &cuda));
    let (shc, shg) = (mk_bf16(&shv, &[b, d], &cpu), mk_bf16(&shv, &[b, d], &cuda));
    let (gc, gg) = (mk_bf16(&gv, &[b, d], &cpu), mk_bf16(&gv, &[b, d], &cuda));
    let (mpc, mpg) = (
        mk_bf16(&mpv, &[b, 3 * d], &cpu),
        mk_bf16(&mpv, &[b, 3 * d], &cuda),
    );
    let (mnc, mng) = (
        mk_bf16(&mnv, &[b, 2 * d], &cpu),
        mk_bf16(&mnv, &[b, 2 * d], &cuda),
    );

    check_bf16(
        "rmsnorm",
        &fused_rmsnorm_bf16(&xc, &wc, 1e-6).unwrap(),
        &fused_rmsnorm_bf16(&xg, &wg, 1e-6).unwrap(),
    );
    check_bf16(
        "adaln",
        &fused_adaln_layernorm_bf16(&xc, &scc, &shc, 1e-6).unwrap(),
        &fused_adaln_layernorm_bf16(&xg, &scg, &shg, 1e-6).unwrap(),
    );
    check_bf16(
        "res_gate",
        &fused_residual_gate_bf16(&xc, &yc, &gc).unwrap(),
        &fused_residual_gate_bf16(&xg, &yg, &gg).unwrap(),
    );
    check_bf16(
        "mod_rmsnorm",
        &fused_modulated_rmsnorm_bf16(&xc, &wc, Some(&scc), Some(&shc), 1e-6).unwrap(),
        &fused_modulated_rmsnorm_bf16(&xg, &wg, Some(&scg), Some(&shg), 1e-6).unwrap(),
    );
    check_bf16(
        "moss_res_gate",
        &moss_residual_gate_bf16(&xc, &yc, &gc).unwrap(),
        &moss_residual_gate_bf16(&xg, &yg, &gg).unwrap(),
    );
    check_bf16(
        "adaln_packed",
        &fused_adaln_layernorm_packed_bf16(&xc, &mpc, 1e-6).unwrap(),
        &fused_adaln_layernorm_packed_bf16(&xg, &mpg, 1e-6).unwrap(),
    );
    check_bf16(
        "res_gate_packed",
        &fused_residual_gate_packed_bf16(&xc, &yc, &mpc).unwrap(),
        &fused_residual_gate_packed_bf16(&xg, &yg, &mpg).unwrap(),
    );
    let (oxc, onc) = residual_gate_adaln_layernorm_packed_bf16(&xc, &yc, &mpc, &mnc, 1e-6).unwrap();
    let (oxg, ong) = residual_gate_adaln_layernorm_packed_bf16(&xg, &yg, &mpg, &mng, 1e-6).unwrap();
    check_bf16("rg_adaln_ox", &oxc, &oxg);
    check_bf16("rg_adaln_on", &onc, &ong);

    // RoPE variants
    let x4v = det(b * s * h * d, 1.5, 0.0);
    let cfv = det(s * d, 0.5, 0.5);
    let sfv = det(s * d, 0.5, 0.0);
    let chv = det(s * (d / 2), 0.5, 0.5);
    let shhv = det(s * (d / 2), 0.5, 0.0);
    check_bf16(
        "rope3d",
        &fused_rope_3d_bshd_bf16(
            &mk_bf16(&x4v, &[b, s, h, d], &cpu),
            &mk_bf16(&cfv, &[s, d], &cpu),
            &mk_bf16(&sfv, &[s, d], &cpu),
        )
        .unwrap(),
        &fused_rope_3d_bshd_bf16(
            &mk_bf16(&x4v, &[b, s, h, d], &cuda),
            &mk_bf16(&cfv, &[s, d], &cuda),
            &mk_bf16(&sfv, &[s, d], &cuda),
        )
        .unwrap(),
    );
    let (xpc, xpg) = (
        mk_bf16(&x4v, &[b, s, h * d], &cpu),
        mk_bf16(&x4v, &[b, s, h * d], &cuda),
    );
    check_bf16(
        "rmsnorm_rope3d",
        &fused_rmsnorm_rope_3d_bshd_bf16(
            &xpc,
            &wc,
            &mk_bf16(&cfv, &[s, d], &cpu),
            &mk_bf16(&sfv, &[s, d], &cpu),
            h,
            d,
            h * d,
            0,
            1e-6,
        )
        .unwrap(),
        &fused_rmsnorm_rope_3d_bshd_bf16(
            &xpg,
            &wg,
            &mk_bf16(&cfv, &[s, d], &cuda),
            &mk_bf16(&sfv, &[s, d], &cuda),
            h,
            d,
            h * d,
            0,
            1e-6,
        )
        .unwrap(),
    );
    check_bf16(
        "rmsnorm_rope_sh",
        &fused_rmsnorm_rope_split_half_bshd_bf16(
            &xpc,
            &wc,
            &mk_f32(&chv, &[s, d / 2], &cpu),
            &mk_f32(&shhv, &[s, d / 2], &cpu),
            h,
            d,
            h * d,
            0,
            1e-6,
        )
        .unwrap(),
        &fused_rmsnorm_rope_split_half_bshd_bf16(
            &xpg,
            &wg,
            &mk_f32(&chv, &[s, d / 2], &cuda),
            &mk_f32(&shhv, &[s, d / 2], &cuda),
            h,
            d,
            h * d,
            0,
            1e-6,
        )
        .unwrap(),
    );
    check_bf16(
        "rmsnorm_rope_il",
        &fused_rmsnorm_rope_interleaved_bshd_bf16(
            &xpc,
            &wc,
            &mk_f32(&chv, &[s, d / 2], &cpu),
            &mk_f32(&shhv, &[s, d / 2], &cpu),
            h,
            d,
            h * d,
            0,
            1e-6,
        )
        .unwrap(),
        &fused_rmsnorm_rope_interleaved_bshd_bf16(
            &xpg,
            &wg,
            &mk_f32(&chv, &[s, d / 2], &cuda),
            &mk_f32(&shhv, &[s, d / 2], &cuda),
            h,
            d,
            h * d,
            0,
            1e-6,
        )
        .unwrap(),
    );
    check_bf16(
        "tanh_gate_res",
        &fused_rmsnorm_tanh_gate_res_bf16(&xc, &yc, &wc, &gc, 1e-6).unwrap(),
        &fused_rmsnorm_tanh_gate_res_bf16(&xg, &yg, &wg, &gg, 1e-6).unwrap(),
    );

    // Activations
    let ugv = det(b * s * 2 * d, 2.0, 0.0);
    let (ugc, ugg) = (
        mk_bf16(&ugv, &[b, s, 2 * d], &cpu),
        mk_bf16(&ugv, &[b, s, 2 * d], &cuda),
    );
    check_bf16(
        "situ",
        &fused_situ_bf16(&ugc).unwrap(),
        &fused_situ_bf16(&ugg).unwrap(),
    );
    check_bf16(
        "swiglu",
        &fused_swiglu_bf16(&ugc).unwrap(),
        &fused_swiglu_bf16(&ugg).unwrap(),
    );
    check_bf16(
        "swiglu_split",
        &fused_swiglu_split_bf16(&xc, &yc).unwrap(),
        &fused_swiglu_split_bf16(&xg, &yg).unwrap(),
    );

    // Attention BHSD
    let (ah, ad) = (2usize, 64usize);
    let qkv_v = det(b * ah * s * ad, 0.5, 0.0);
    check_bf16(
        "flash_attn_bf16",
        &flash_attn_bf16(
            &mk_bf16(&qkv_v, &[b, ah, s, ad], &cpu),
            &mk_bf16(&qkv_v, &[b, ah, s, ad], &cpu),
            &mk_bf16(&qkv_v, &[b, ah, s, ad], &cpu),
            (ad as f32).sqrt().recip(),
            false,
        )
        .unwrap(),
        &flash_attn_bf16(
            &mk_bf16(&qkv_v, &[b, ah, s, ad], &cuda),
            &mk_bf16(&qkv_v, &[b, ah, s, ad], &cuda),
            &mk_bf16(&qkv_v, &[b, ah, s, ad], &cuda),
            (ad as f32).sqrt().recip(),
            false,
        )
        .unwrap(),
    );

    // Packed QKV RMSNorm + 3D RoPE + SageAttention2++ (CUDA kernel requires D == 128)
    let (rh, rd) = (2usize, 128usize);
    let rqkv_dim = 3 * rh * rd;
    let rqkv_v = det(b * s * rqkv_dim, 0.8, 0.0);
    let rqnw_v = det(rd, 0.3, 1.0);
    let rknw_v = det(rd, 0.3, 1.0);
    let rcos_v = det(s * rd, 0.5, 0.7);
    let rsin_v = det(s * rd, 0.5, 0.0);
    let rscale = (rd as f32).sqrt().recip();
    let qr_c = sage2pp_qkv_rope_bshd_bf16(
        &mk_bf16(&rqkv_v, &[b, s, rqkv_dim], &cpu),
        &mk_bf16(&rqnw_v, &[rd], &cpu),
        &mk_bf16(&rknw_v, &[rd], &cpu),
        &mk_bf16(&rcos_v, &[s, rd], &cpu),
        &mk_bf16(&rsin_v, &[s, rd], &cpu),
        rh,
        rd,
        1e-6,
        rscale,
    )
    .unwrap();
    let qr_g = sage2pp_qkv_rope_bshd_bf16(
        &mk_bf16(&rqkv_v, &[b, s, rqkv_dim], &cuda),
        &mk_bf16(&rqnw_v, &[rd], &cuda),
        &mk_bf16(&rknw_v, &[rd], &cuda),
        &mk_bf16(&rcos_v, &[s, rd], &cuda),
        &mk_bf16(&rsin_v, &[s, rd], &cuda),
        rh,
        rd,
        1e-6,
        rscale,
    )
    .unwrap();
    let qr_sim = cosine_sim(&to_f32(&qr_c), &to_f32(&qr_g));
    assert!(
        qr_sim > 0.99,
        "sage2pp_qkv_rope_bshd_bf16 cosine_sim={qr_sim} <= 0.99"
    );

    // VAE NHWC ops
    let (vh, vw, vc, vco) = (4usize, 4usize, 8usize, 8usize);
    let vxv = det(b * vh * vw * vc, 1.0, 0.0);
    let vw1 = det(vco * vc, 0.4, 0.0);
    let vw3 = det(vco * 9 * vc, 0.2, 0.0);
    let vb = det(vco, 0.1, 0.0);
    let vs = det(b * vh * vw * vco, 0.3, 0.0);
    let vgw = det(vc, 0.3, 1.0);
    let vgb = det(vc, 0.1, 0.0);
    let (vxc, vxg) = (
        mk_bf16(&vxv, &[b, vh, vw, vc], &cpu),
        mk_bf16(&vxv, &[b, vh, vw, vc], &cuda),
    );
    check_bf16(
        "conv1x1",
        &conv2d_nhwc_bf16(
            &vxc,
            &mk_bf16(&vw1, &[vco, 1, 1, vc], &cpu),
            Some(&mk_bf16(&vb, &[vco], &cpu)),
            Some(&mk_bf16(&vs, &[b, vh, vw, vco], &cpu)),
            1,
            0,
        )
        .unwrap(),
        &conv2d_nhwc_bf16(
            &vxg,
            &mk_bf16(&vw1, &[vco, 1, 1, vc], &cuda),
            Some(&mk_bf16(&vb, &[vco], &cuda)),
            Some(&mk_bf16(&vs, &[b, vh, vw, vco], &cuda)),
            1,
            0,
        )
        .unwrap(),
    );
    check_bf16(
        "conv3x3",
        &conv2d_nhwc_bf16(
            &vxc,
            &mk_bf16(&vw3, &[vco, 3, 3, vc], &cpu),
            Some(&mk_bf16(&vb, &[vco], &cpu)),
            None,
            3,
            1,
        )
        .unwrap(),
        &conv2d_nhwc_bf16(
            &vxg,
            &mk_bf16(&vw3, &[vco, 3, 3, vc], &cuda),
            Some(&mk_bf16(&vb, &[vco], &cuda)),
            None,
            3,
            1,
        )
        .unwrap(),
    );
    check_bf16(
        "nhwc_groupnorm",
        &fused_nhwc_groupnorm_bf16(
            &vxc,
            &mk_bf16(&vgw, &[vc], &cpu),
            &mk_bf16(&vgb, &[vc], &cpu),
            2,
            1e-5,
            true,
        )
        .unwrap(),
        &fused_nhwc_groupnorm_bf16(
            &vxg,
            &mk_bf16(&vgw, &[vc], &cuda),
            &mk_bf16(&vgb, &[vc], &cuda),
            2,
            1e-5,
            true,
        )
        .unwrap(),
    );
    check_bf16(
        "nhwc_rmsnorm",
        &fused_nhwc_rmsnorm_bf16(&vxc, &mk_bf16(&vgw, &[vc], &cpu), true).unwrap(),
        &fused_nhwc_rmsnorm_bf16(&vxg, &mk_bf16(&vgw, &[vc], &cuda), true).unwrap(),
    );

    // Philox PRNG exact parity (< 1e-5)
    let pc = to_f32(&philox_randn_f32(&[1, 16, 4, 4], 12345, 7, &cpu).unwrap());
    let pg = to_f32(&philox_randn_f32(&[1, 16, 4, 4], 12345, 7, &cuda).unwrap());
    for (i, (&a, &b)) in pc.iter().zip(pg.iter()).enumerate() {
        assert!((a - b).abs() < 1e-5, "philox idx={i}: cpu={a} cuda={b}");
    }

    // Sampler step parity
    let xc_lat = philox_randn_f32(&[1, 16, 4, 4], 99, 0, &cpu).unwrap();
    let xg_lat = philox_randn_f32(&[1, 16, 4, 4], 99, 0, &cuda).unwrap();
    let vv = det(256, 1.0, 0.0);
    euler_step_f32_v(&xc_lat, &mk_f32(&vv, &[1, 16, 4, 4], &cpu), -0.1).unwrap();
    euler_step_f32_v(&xg_lat, &mk_f32(&vv, &[1, 16, 4, 4], &cuda), -0.1).unwrap();
    for (i, (&a, &b)) in to_f32(&xc_lat)
        .iter()
        .zip(to_f32(&xg_lat).iter())
        .enumerate()
    {
        assert!((a - b).abs() < 1e-5, "euler idx={i}: cpu={a} cuda={b}");
    }
    let prev_c = Tensor::zeros((1, 16, 4, 4), DType::F32, &cpu).unwrap();
    let prev_g = Tensor::zeros((1, 16, 4, 4), DType::F32, &cuda).unwrap();
    let vbv = det(512, 1.0, 0.0);
    cfg_dpmpp2m_step_f32(
        &xc_lat,
        &mk_bf16(&vbv, &[2, 16, 4, 4], &cpu),
        &prev_c,
        false,
        2,
        4.5,
        0.8,
        0.9,
        0.5,
    )
    .unwrap();
    cfg_dpmpp2m_step_f32(
        &xg_lat,
        &mk_bf16(&vbv, &[2, 16, 4, 4], &cuda),
        &prev_g,
        false,
        2,
        4.5,
        0.8,
        0.9,
        0.5,
    )
    .unwrap();
    cfg_dpmpp2m_step_f32(
        &xc_lat,
        &mk_bf16(&vbv, &[2, 16, 4, 4], &cpu),
        &prev_c,
        true,
        2,
        4.5,
        0.6,
        0.85,
        0.5,
    )
    .unwrap();
    cfg_dpmpp2m_step_f32(
        &xg_lat,
        &mk_bf16(&vbv, &[2, 16, 4, 4], &cuda),
        &prev_g,
        true,
        2,
        4.5,
        0.6,
        0.85,
        0.5,
    )
    .unwrap();
    for (i, (&a, &b)) in to_f32(&xc_lat)
        .iter()
        .zip(to_f32(&xg_lat).iter())
        .enumerate()
    {
        assert!(
            (a - b).abs() < 1e-4,
            "cfg_dpmpp2m idx={i}: cpu={a} cuda={b}"
        );
    }
}

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na * nb).sqrt();
    if denom == 0.0 { 1.0 } else { dot / denom }
}

fn pack_blocked(scales: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let n_rb = rows.div_ceil(128);
    let n_cb = cols.div_ceil(4);
    let mut out = vec![0u8; n_rb * 128 * n_cb * 4];
    for rb in 0..n_rb {
        for r_local in 0..128 {
            let r = rb * 128 + r_local;
            let g = r_local / 32;
            let r_in = r_local % 32;
            for cb in 0..n_cb {
                for c_in in 0..4 {
                    let c = cb * 4 + c_in;
                    let val = if r < rows && c < cols {
                        scales[r * cols + c]
                    } else {
                        0
                    };
                    let dst = (((rb * n_cb + cb) * 32 + r_in) * 4 + g) * 4 + c_in;
                    out[dst] = val;
                }
            }
        }
    }
    out
}

fn fp4_lut_val(code: u8) -> f32 {
    const LUT: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    LUT[(code & 0x0F) as usize]
}

fn make_synth_nvfp4(n: usize, k: usize) -> (Vec<u8>, Vec<u8>, [usize; 2], Vec<f32>, f32) {
    let packed_cols = k / 2;
    let scale_cols = k / 16;
    let rows_pad = n.div_ceil(128) * 128;
    let scale_cols_pad = scale_cols.div_ceil(4) * 4;
    let scale_2 = 0.25f32;
    // FP8 E4M3 code 0x38 = 1.0
    let scales_raw = vec![0x38u8; n * scale_cols];
    let scales_blk = pack_blocked(&scales_raw, n, scale_cols);
    let mut w_packed = Vec::with_capacity(n * packed_cols);
    let mut w_ref = Vec::with_capacity(n * k);
    for r in 0..n {
        for p in 0..packed_cols {
            let hi = ((r * 7 + p * 3 + 1) % 15) as u8;
            let lo = ((r * 5 + p * 11 + 2) % 15) as u8;
            w_packed.push((hi << 4) | lo);
            w_ref.push(fp4_lut_val(hi) * scale_2);
            w_ref.push(fp4_lut_val(lo) * scale_2);
        }
    }
    (
        w_packed,
        scales_blk,
        [rows_pad, scale_cols_pad],
        w_ref,
        scale_2,
    )
}

fn make_synth_mxfp8(n: usize, k: usize) -> (Vec<u8>, Vec<u8>, [usize; 2], Vec<f32>) {
    let scale_cols = k / 32;
    let rows_pad = n.div_ceil(128) * 128;
    let scale_cols_pad = scale_cols.div_ceil(4) * 4;
    // E8M0 code 125 = 2^-2 = 0.25
    let scales_raw = vec![125u8; n * scale_cols];
    let scales_blk = pack_blocked(&scales_raw, n, scale_cols);
    // FP8 E4M3 codes 0x30 = 0.5, 0xB0 = -0.5, 0x38 = 1.0, 0xB8 = -1.0
    let codes = [0x30u8, 0xB0, 0x38, 0xB8];
    let vals = [0.5f32, -0.5, 1.0, -1.0];
    let mut w_fp8 = Vec::with_capacity(n * k);
    let mut w_ref = Vec::with_capacity(n * k);
    for r in 0..n {
        for c in 0..k {
            let idx = (r * 13 + c * 7) % codes.len();
            w_fp8.push(codes[idx]);
            w_ref.push(vals[idx] * 0.25);
        }
    }
    (w_fp8, scales_blk, [rows_pad, scale_cols_pad], w_ref)
}

#[test]
fn cpu_quantized_linear_nvfp4_mxfp8_int8_convrot() {
    let dev = Device::Cpu;
    let (m, n, k) = (16usize, 260usize, 256usize); // n > TILE_N (256) exercises multi-tile loop
    let xv = det(m * k, 1.5, 0.1);
    let x = mk_bf16(&xv, &[m, k], &dev);
    let xr = to_f32(&x);

    // 1. NVFP4
    let (wf4, sf4, sf4_shape, wf4_ref, s2) = make_synth_nvfp4(n, k);
    let wf4_t = Tensor::from_slice(&wf4, (n, k / 2), &dev).unwrap();
    let sf4_t = Tensor::from_slice(&sf4, (sf4_shape[0], sf4_shape[1]), &dev).unwrap();
    let y_f4 = to_f32(&nvfp4_linear(&x, &wf4_t, &sf4_t, s2).expect("cpu nvfp4"));
    let mut y_f4_ref = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += xr[i * k + p] * wf4_ref[j * k + p];
            }
            y_f4_ref[i * n + j] = acc;
        }
    }
    assert!(cosine_sim(&y_f4, &y_f4_ref) > 0.9999);

    // 2. SwiGLU + NVFP4 (packed and split)
    let ugv = det(m * 2 * k, 1.5, 0.0);
    let ug = mk_bf16(&ugv, &[m, 2 * k], &dev);
    let x1 = ug.narrow(1, 0, k).unwrap().contiguous().unwrap();
    let x3 = ug.narrow(1, k, k).unwrap().contiguous().unwrap();
    let y_sw = to_f32(&swiglu_nvfp4_linear(&ug, &wf4_t, &sf4_t, s2).expect("cpu swiglu nvfp4"));
    let y_sws =
        to_f32(&swiglu_split_nvfp4_linear(&x1, &x3, &wf4_t, &sf4_t, s2).expect("cpu swiglu split"));
    assert_eq!(y_sw, y_sws);
    assert_all_finite(&y_sw, "cpu swiglu nvfp4");

    // 3. MXFP8
    let (wf8, sf8, sf8_shape, wf8_ref) = make_synth_mxfp8(n, k);
    let wf8_t = Tensor::from_slice(&wf8, (n, k), &dev).unwrap();
    let sf8_t = Tensor::from_slice(&sf8, (sf8_shape[0], sf8_shape[1]), &dev).unwrap();
    let y_f8 = to_f32(&mxfp8_linear(&x, &wf8_t, &sf8_t).expect("cpu mxfp8"));
    let mut y_f8_ref = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for p in 0..k {
                acc += xr[i * k + p] * wf8_ref[j * k + p];
            }
            y_f8_ref[i * n + j] = acc;
        }
    }
    assert!(cosine_sim(&y_f8, &y_f8_ref) > 0.9999);

    // 4. INT8 rowwise (groupsize=0 and 256, scale_len=1 and N)
    let wi8: Vec<i8> = (0..(n * k))
        .map(|i| ((i * 29 + 3) % 121) as i8 - 60)
        .collect();
    let wi8_t = Tensor::from_slice(&wi8, (n, k), &dev).unwrap();
    let ws1 = Tensor::from_slice(&[0.01f32], (1,), &dev).unwrap();
    let wsn = Tensor::from_slice(&vec![0.01f32; n], (n,), &dev).unwrap();
    let y_i8_0_1 = to_f32(&int8_convrot_linear_bf16(&x, &wi8_t, &ws1, 0).expect("i8 g0 s1"));
    let y_i8_0_n = to_f32(&int8_convrot_linear_bf16(&x, &wi8_t, &wsn, 0).expect("i8 g0 sn"));
    assert_eq!(y_i8_0_1, y_i8_0_n);
    let y_i8_256 = to_f32(&int8_convrot_linear_bf16(&x, &wi8_t, &wsn, 256).expect("i8 g256"));
    let y_situ = to_f32(&situ_int8_convrot_linear_bf16(&ug, &wi8_t, &wsn, 256).expect("situ g256"));
    assert_all_finite(&y_i8_256, "i8 g256");
    assert_all_finite(&y_situ, "situ g256");
    assert!(int8_convrot_linear_bf16(&x, &wi8_t, &wsn, 64).is_err());
}

#[cfg(feature = "cuda")]
#[test]
fn cpu_vs_cuda_quantized_linear_parity() {
    let cpu = Device::Cpu;
    let cuda = Device::new_cuda(0).expect("cuda 0");
    let (m, n, k) = (128usize, 128usize, 256usize);
    let xv = det(m * k, 1.5, 0.05);
    let xc = mk_bf16(&xv, &[m, k], &cpu);
    let xg = mk_bf16(&xv, &[m, k], &cuda);
    let ugv = det(m * 2 * k, 1.2, 0.0);
    let ugc = mk_bf16(&ugv, &[m, 2 * k], &cpu);
    let ugg = mk_bf16(&ugv, &[m, 2 * k], &cuda);

    // 1. NVFP4 + SwiGLU NVFP4 (packed & split)
    let (wf4, sf4, sf4_shape, _, s2) = make_synth_nvfp4(n, k);
    let wf4c = Tensor::from_slice(&wf4, (n, k / 2), &cpu).unwrap();
    let sf4c = Tensor::from_slice(&sf4, (sf4_shape[0], sf4_shape[1]), &cpu).unwrap();
    let wf4g = Tensor::from_slice(&wf4, (n, k / 2), &cuda).unwrap();
    let sf4g = Tensor::from_slice(&sf4, (sf4_shape[0], sf4_shape[1]), &cuda).unwrap();
    let cos_f4 = cosine_sim(
        &to_f32(&nvfp4_linear(&xc, &wf4c, &sf4c, s2).unwrap()),
        &to_f32(&nvfp4_linear(&xg, &wf4g, &sf4g, s2).unwrap()),
    );
    assert!(cos_f4 > 0.985, "nvfp4 cosine={cos_f4}");
    let cos_sw = cosine_sim(
        &to_f32(&swiglu_nvfp4_linear(&ugc, &wf4c, &sf4c, s2).unwrap()),
        &to_f32(&swiglu_nvfp4_linear(&ugg, &wf4g, &sf4g, s2).unwrap()),
    );
    assert!(cos_sw > 0.985, "swiglu_nvfp4 cosine={cos_sw}");
    let x1c = ugc.narrow(1, 0, k).unwrap().contiguous().unwrap();
    let x3c = ugc.narrow(1, k, k).unwrap().contiguous().unwrap();
    let x1g = ugg.narrow(1, 0, k).unwrap().contiguous().unwrap();
    let x3g = ugg.narrow(1, k, k).unwrap().contiguous().unwrap();
    let cos_sws = cosine_sim(
        &to_f32(&swiglu_split_nvfp4_linear(&x1c, &x3c, &wf4c, &sf4c, s2).unwrap()),
        &to_f32(&swiglu_split_nvfp4_linear(&x1g, &x3g, &wf4g, &sf4g, s2).unwrap()),
    );
    assert!(cos_sws > 0.985, "swiglu_split_nvfp4 cosine={cos_sws}");

    // 2. MXFP8
    let (wf8, sf8, sf8_shape, _) = make_synth_mxfp8(n, k);
    let wf8c = Tensor::from_slice(&wf8, (n, k), &cpu).unwrap();
    let sf8c = Tensor::from_slice(&sf8, (sf8_shape[0], sf8_shape[1]), &cpu).unwrap();
    let wf8g = Tensor::from_slice(&wf8, (n, k), &cuda).unwrap();
    let sf8g = Tensor::from_slice(&sf8, (sf8_shape[0], sf8_shape[1]), &cuda).unwrap();
    let cos_f8 = cosine_sim(
        &to_f32(&mxfp8_linear(&xc, &wf8c, &sf8c).unwrap()),
        &to_f32(&mxfp8_linear(&xg, &wf8g, &sf8g).unwrap()),
    );
    assert!(cos_f8 > 0.995, "mxfp8 cosine={cos_f8}");

    // 3. INT8 ConvRot (groupsize=0 and 256) + SiTU INT8 ConvRot (256)
    let wi8: Vec<i8> = (0..(n * k))
        .map(|i| ((i * 29 + 3) % 121) as i8 - 60)
        .collect();
    let wsn_v: Vec<f32> = (0..n).map(|i| 0.005 + (i % 7) as f32 * 0.001).collect();
    let wi8c = Tensor::from_slice(&wi8, (n, k), &cpu).unwrap();
    let wsnc = Tensor::from_slice(&wsn_v, (n,), &cpu).unwrap();
    let wi8g = Tensor::from_slice(&wi8, (n, k), &cuda).unwrap();
    let wsng = Tensor::from_slice(&wsn_v, (n,), &cuda).unwrap();
    let cos_i8_0 = cosine_sim(
        &to_f32(&int8_convrot_linear_bf16(&xc, &wi8c, &wsnc, 0).unwrap()),
        &to_f32(&int8_convrot_linear_bf16(&xg, &wi8g, &wsng, 0).unwrap()),
    );
    assert!(cos_i8_0 > 0.995, "int8 g0 cosine={cos_i8_0}");
    let cos_i8_256 = cosine_sim(
        &to_f32(&int8_convrot_linear_bf16(&xc, &wi8c, &wsnc, 256).unwrap()),
        &to_f32(&int8_convrot_linear_bf16(&xg, &wi8g, &wsng, 256).unwrap()),
    );
    assert!(cos_i8_256 > 0.995, "int8 g256 cosine={cos_i8_256}");
    let cos_situ = cosine_sim(
        &to_f32(&situ_int8_convrot_linear_bf16(&ugc, &wi8c, &wsnc, 256).unwrap()),
        &to_f32(&situ_int8_convrot_linear_bf16(&ugg, &wi8g, &wsng, 256).unwrap()),
    );
    assert!(cos_situ > 0.995, "situ int8 g256 cosine={cos_situ}");
}
