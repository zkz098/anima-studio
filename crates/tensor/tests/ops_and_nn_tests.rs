#![cfg(feature = "cuda")]

use std::collections::HashMap;
use std::sync::Arc;

use anima_tensor::nn::{Embedding, GroupNorm, LayerNorm, Linear, RmsNorm};
use anima_tensor::{DType, Device, Tensor, WeightStore};
use half::{bf16, f16};

fn det(n: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + 17) % 89) as f32 / 89.0 - 0.5) * scale + bias)
        .collect()
}

fn max_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

#[test]
fn ops_contiguous_cast_cat_and_index_select() {
    let dev = Device::new_cuda(0).expect("cuda 0");

    // contiguous on transposed 3D tensor
    let vals = det(2 * 3 * 4, 2.0, 0.0);
    let t = Tensor::from_slice(&vals, (2, 3, 4), &dev).expect("t");
    let tr = t.transpose(1, 2).expect("tr").contiguous().expect("contig");
    assert!(tr.is_contiguous());
    let cpu_tr = Tensor::from_slice(&vals, (2, 3, 4), &Device::Cpu)
        .expect("cpu")
        .transpose(1, 2)
        .expect("tr")
        .to_vec1::<f32>()
        .expect("vec");
    assert_eq!(
        max_diff_f32(&tr.to_vec1::<f32>().expect("tr vec"), &cpu_tr),
        0.0
    );

    // to_dtype roundtrips F32 -> BF16 -> F32 and F32 -> F16 -> F32
    let bf = t.to_dtype(DType::BF16).expect("bf16");
    let back_bf = bf
        .to_dtype(DType::F32)
        .expect("f32")
        .to_vec1::<f32>()
        .expect("v");
    let exp_bf: Vec<f32> = vals.iter().map(|&x| bf16::from_f32(x).to_f32()).collect();
    assert_eq!(max_diff_f32(&back_bf, &exp_bf), 0.0);

    let hf = t.to_dtype(DType::F16).expect("f16");
    let back_hf = hf
        .to_dtype(DType::F32)
        .expect("f32")
        .to_vec1::<f32>()
        .expect("v");
    let exp_hf: Vec<f32> = vals.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
    assert_eq!(max_diff_f32(&back_hf, &exp_hf), 0.0);

    // cat along dim 1
    let a = Tensor::from_slice(&det(2 * 2 * 3, 1.0, 0.0), (2, 2, 3), &dev).expect("a");
    let b = Tensor::from_slice(&det(2 * 3 * 3, 1.0, 1.0), (2, 3, 3), &dev).expect("b");
    let c = Tensor::cat(&[&a, &b], 1).expect("cat");
    assert_eq!(c.dims(), &[2, 5, 3]);
    let ca = c.narrow(1, 0, 2).expect("na").contiguous().expect("cna");
    let cb = c.narrow(1, 2, 3).expect("nb").contiguous().expect("cnb");
    assert_eq!(
        ca.to_vec1::<f32>().expect("va"),
        a.to_vec1::<f32>().expect("va0")
    );
    assert_eq!(
        cb.to_vec1::<f32>().expect("vb"),
        b.to_vec1::<f32>().expect("vb0")
    );

    // Embedding / index_select
    let table = Tensor::from_slice(&det(8 * 4, 1.0, 0.0), (8, 4), &dev).expect("table");
    let ids = Tensor::from_slice(&[2i64, 0, 7, 2], (2, 2), &dev).expect("ids");
    let emb = Embedding::new(table.clone()).forward(&ids).expect("emb");
    assert_eq!(emb.dims(), &[2, 2, 4]);
    let tv = table.to_vec1::<f32>().expect("tv");
    let ev = emb.to_vec1::<f32>().expect("ev");
    assert_eq!(&ev[0..4], &tv[8..12]);
    assert_eq!(&ev[4..8], &tv[0..4]);
    assert_eq!(&ev[8..12], &tv[28..32]);
    assert_eq!(&ev[12..16], &tv[8..12]);
}

#[test]
fn ops_elementwise_softmax_and_reduce() {
    let dev = Device::new_cuda(0).expect("cuda 0");
    let x_vals = det(2 * 8, 4.0, 0.0);
    let b_vals = det(8, 1.0, 0.5);
    let x = Tensor::from_slice(&x_vals, (2, 8), &dev).expect("x");
    let b = Tensor::from_slice(&b_vals, (8,), &dev).expect("b");

    let add = x
        .broadcast_add(&b)
        .expect("add")
        .to_vec1::<f32>()
        .expect("v");
    let exp_add: Vec<f32> = (0..16).map(|i| x_vals[i] + b_vals[i % 8]).collect();
    assert!(max_diff_f32(&add, &exp_add) < 1e-6);

    let aff = x
        .affine(2.5, -0.3)
        .expect("aff")
        .to_vec1::<f32>()
        .expect("v");
    let exp_aff: Vec<f32> = x_vals.iter().map(|&v| v * 2.5 - 0.3).collect();
    assert!(max_diff_f32(&aff, &exp_aff) < 1e-5);

    let silu = x.silu().expect("silu").to_vec1::<f32>().expect("v");
    let exp_silu: Vec<f32> = x_vals.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
    assert!(max_diff_f32(&silu, &exp_silu) < 1e-5);

    let cl = x
        .clamp(-0.5, 0.5)
        .expect("clamp")
        .to_vec1::<f32>()
        .expect("v");
    let exp_cl: Vec<f32> = x_vals.iter().map(|&v| v.clamp(-0.5, 0.5)).collect();
    assert_eq!(max_diff_f32(&cl, &exp_cl), 0.0);

    let sm = x
        .softmax_last_dim()
        .expect("sm")
        .to_vec1::<f32>()
        .expect("v");
    let row0_sum: f32 = sm[0..8].iter().sum();
    let row1_sum: f32 = sm[8..16].iter().sum();
    assert!((row0_sum - 1.0).abs() < 1e-5);
    assert!((row1_sum - 1.0).abs() < 1e-5);

    let s = x.sum_last_dim().expect("sum").to_vec1::<f32>().expect("v");
    assert!((s[0] - x_vals[0..8].iter().sum::<f32>()).abs() < 1e-4);
    let m = x
        .mean_last_dim()
        .expect("mean")
        .to_vec1::<f32>()
        .expect("v");
    assert!((m[1] - x_vals[8..16].iter().sum::<f32>() / 8.0).abs() < 1e-4);
    let mx = x.max_last_dim().expect("max").to_vec1::<f32>().expect("v");
    assert!(
        (mx[0]
            - x_vals[0..8]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max))
        .abs()
            < 1e-6
    );
    let mn = x.min_last_dim().expect("min").to_vec1::<f32>().expect("v");
    assert!((mn[1] - x_vals[8..16].iter().copied().fold(f32::INFINITY, f32::min)).abs() < 1e-6);
}

#[test]
fn ops_matmul_nn_layers_and_weight_store() {
    let dev = Device::new_cuda(0).expect("cuda 0");

    // 2D & 3D batched matmul parity vs CPU reference
    let (batch, m, k, n) = (2, 4, 8, 6);
    let a_vals = det(batch * m * k, 1.0, 0.0);
    let b_vals = det(batch * k * n, 1.0, 0.0);
    let aa = Tensor::from_slice(&a_vals, (batch, m, k), &dev).expect("aa");
    let ab = Tensor::from_slice(&b_vals, (batch, k, n), &dev).expect("ab");
    let a_out = aa.matmul(&ab).expect("a mm").to_vec1::<f32>().expect("av");
    let mut ref_out = vec![0.0f32; batch * m * n];
    for bi in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f32;
                for l in 0..k {
                    acc += a_vals[(bi * m + i) * k + l] * b_vals[(bi * k + l) * n + j];
                }
                ref_out[(bi * m + i) * n + j] = acc;
            }
        }
    }
    assert!(max_diff_f32(&a_out, &ref_out) < 1e-4);

    // nn::Linear (BF16 with bias)
    let x_vals = det(m * k, 1.0, 0.0);
    let w_vals = det(n * k, 0.5, 0.0);
    let bias_vals = det(n, 0.5, 0.1);
    let x_bf = Tensor::from_slice(&x_vals, (m, k), &dev)
        .expect("x")
        .to_dtype(DType::BF16)
        .expect("bf");
    let w_bf = Tensor::from_slice(&w_vals, (n, k), &dev)
        .expect("w")
        .to_dtype(DType::BF16)
        .expect("bf");
    let b_bf = Tensor::from_slice(&bias_vals, (n,), &dev)
        .expect("b")
        .to_dtype(DType::BF16)
        .expect("bf");
    let lin_out = Linear::new(w_bf, Some(b_bf))
        .forward(&x_bf)
        .expect("lin")
        .to_dtype(DType::F32)
        .expect("f32")
        .to_vec1::<f32>()
        .expect("v");
    let mut exp_lin = vec![0.0f32; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = bias_vals[j];
            for l in 0..k {
                acc += x_vals[i * k + l] * w_vals[j * k + l];
            }
            exp_lin[i * n + j] = acc;
        }
    }
    assert!(max_diff_f32(&lin_out, &exp_lin) < 5e-2);

    // RmsNorm, LayerNorm, GroupNorm
    let norm_w = Tensor::from_slice(&det(k, 0.5, 1.0), (k,), &dev).expect("nw");
    let norm_b = Tensor::from_slice(&det(k, 0.2, 0.0), (k,), &dev).expect("nb");
    let x_f32 = Tensor::from_slice(&x_vals, (m, k), &dev).expect("xf");
    let rms = RmsNorm::new(norm_w.clone(), 1e-6)
        .forward(&x_f32)
        .expect("rms")
        .to_vec1::<f32>()
        .expect("v");
    assert_eq!(rms.len(), m * k);
    let ln = LayerNorm::new(Some(norm_w), Some(norm_b), 1e-5)
        .forward(&x_f32)
        .expect("ln")
        .to_vec1::<f32>()
        .expect("v");
    let row0_mean: f32 = ln[0..k].iter().sum::<f32>() / k as f32;
    assert!(row0_mean.is_finite());

    let gn_in = Tensor::from_slice(&det(2 * 4 * 4 * 4, 1.0, 0.0), (2, 4, 4, 4), &dev).expect("gni");
    let gn_out = GroupNorm::new(None, None, 2, 4, 1e-5)
        .expect("gn new")
        .forward(&gn_in)
        .expect("gn")
        .to_vec1::<f32>()
        .expect("v");
    let g0_mean: f32 = gn_out[0..32].iter().sum::<f32>() / 32.0;
    assert!(g0_mean.abs() < 1e-5);

    // WeightStore + VarPrefix roundtrip via temp safetensors file
    let raw_bytes: Vec<u8> = w_vals.iter().flat_map(|v| v.to_ne_bytes()).collect();
    let mut map = HashMap::new();
    map.insert(
        "block.proj.weight".to_string(),
        safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![n, k], &raw_bytes)
            .expect("tv"),
    );
    let encoded = safetensors::serialize(&map, None).expect("serialize");
    let tmp_path = std::env::temp_dir().join(format!(
        "anima_tensor_ws_test_{}.safetensors",
        std::process::id()
    ));
    std::fs::write(&tmp_path, encoded).expect("write tmp");
    let store = Arc::new(
        WeightStore::from_safetensors_file(&tmp_path, DType::BF16, &dev).expect("load store"),
    );
    let loaded = store
        .var_prefix()
        .pp("block")
        .pp("proj")
        .get((n, k), "weight")
        .expect("get weight");
    assert_eq!(loaded.dtype(), DType::BF16);
    assert_eq!(loaded.dims(), &[n, k]);
    let loaded_f32 = loaded
        .to_dtype(DType::F32)
        .expect("to f32")
        .to_vec1::<f32>()
        .expect("vec");
    let exp_w: Vec<f32> = w_vals.iter().map(|&v| bf16::from_f32(v).to_f32()).collect();
    assert_eq!(max_diff_f32(&loaded_f32, &exp_w), 0.0);
    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn cpu_vs_cuda_parity_f32_and_bf16() {
    let cuda = Device::new_cuda(0).expect("cuda 0");
    let cpu = Device::Cpu;
    let (m, k, n) = (17, 32, 24);
    let x_vals = det(m * k, 3.0, 0.2);
    let b_vals = det(k, 1.0, -0.3);
    let w_vals = det(n * k, 1.0, 0.0);
    let bias_vals = det(n, 0.4, 0.1);
    let nw_vals = det(k, 0.5, 1.0);
    let nb_vals = det(k, 0.2, 0.0);
    let gn_vals = det(2 * 8 * 4 * 4, 2.0, 0.1);

    for (dtype, atol, rtol) in [
        (DType::F32, 1e-4f32, 1e-4f32),
        (DType::BF16, 2e-2f32, 1e-2f32),
    ] {
        let mk = |v: &[f32], s: &[usize], d: &Device| {
            Tensor::from_slice(v, s, d)
                .expect("from_slice")
                .to_dtype(dtype)
                .expect("cast")
        };
        let to_f32 = |t: &Tensor| {
            t.to_device(&Device::Cpu)
                .expect("d2h")
                .to_dtype(DType::F32)
                .expect("f32")
                .to_vec1::<f32>()
                .expect("v")
        };

        let xc = mk(&x_vals, &[m, k], &cpu);
        let xg = mk(&x_vals, &[m, k], &cuda);
        let bc = mk(&b_vals, &[k], &cpu);
        let bg = mk(&b_vals, &[k], &cuda);

        let check = |name: &str, a: Tensor, b: Tensor| {
            let va = to_f32(&a);
            let vb = to_f32(&b);
            assert_eq!(va.len(), vb.len());
            for (i, (&x, &y)) in va.iter().zip(vb.iter()).enumerate() {
                let diff = (x - y).abs();
                let limit = atol + rtol * y.abs();
                assert!(
                    diff <= limit,
                    "{name} ({dtype:?}) idx={i}: cpu={x} cuda={y} diff={diff} > limit={limit}"
                );
            }
        };

        check(
            "broadcast_add",
            xc.broadcast_add(&bc).unwrap(),
            xg.broadcast_add(&bg).unwrap(),
        );
        check("gelu", xc.gelu().unwrap(), xg.gelu().unwrap());
        check("silu", xc.silu().unwrap(), xg.silu().unwrap());
        check(
            "softmax_last_dim",
            xc.softmax_last_dim().unwrap(),
            xg.softmax_last_dim().unwrap(),
        );

        let wc = mk(&w_vals, &[n, k], &cpu);
        let wg = mk(&w_vals, &[n, k], &cuda);
        let biasc = mk(&bias_vals, &[n], &cpu);
        let biasg = mk(&bias_vals, &[n], &cuda);
        check(
            "matmul",
            xc.matmul(&wc.transpose(0, 1).unwrap()).unwrap(),
            xg.matmul(&wg.transpose(0, 1).unwrap()).unwrap(),
        );
        check(
            "linear",
            xc.linear(&wc, Some(&biasc)).unwrap(),
            xg.linear(&wg, Some(&biasg)).unwrap(),
        );

        let nwc = mk(&nw_vals, &[k], &cpu);
        let nwg = mk(&nw_vals, &[k], &cuda);
        let nbc = mk(&nb_vals, &[k], &cpu);
        let nbg = mk(&nb_vals, &[k], &cuda);
        check(
            "rmsnorm",
            RmsNorm::new(nwc.clone(), 1e-6).forward(&xc).unwrap(),
            RmsNorm::new(nwg.clone(), 1e-6).forward(&xg).unwrap(),
        );
        check(
            "layernorm",
            LayerNorm::new(Some(nwc), Some(nbc), 1e-5)
                .forward(&xc)
                .unwrap(),
            LayerNorm::new(Some(nwg), Some(nbg), 1e-5)
                .forward(&xg)
                .unwrap(),
        );

        let gnc = mk(&gn_vals, &[2, 8, 4, 4], &cpu);
        let gng = mk(&gn_vals, &[2, 8, 4, 4], &cuda);
        check(
            "groupnorm",
            GroupNorm::new(None, None, 4, 8, 1e-5)
                .unwrap()
                .forward(&gnc)
                .unwrap(),
            GroupNorm::new(None, None, 4, 8, 1e-5)
                .unwrap()
                .forward(&gng)
                .unwrap(),
        );
    }
}
