use std::sync::Arc;

use anima_tensor::nn::{Embedding, GroupNorm, LayerNorm, Linear, RmsNorm};
use anima_tensor::{DType, Device, Layout, Shape, Tensor};
use half::bf16;

fn det(n: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + 17) % 89) as f32 / 89.0 - 0.5) * scale + bias)
        .collect()
}

fn max_diff(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn to_f32_vec(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .expect("to_f32")
        .to_vec1::<f32>()
        .expect("vec1")
}

fn make_tensor(vals: &[f32], shape: impl Into<Shape>, dtype: DType) -> Tensor {
    Tensor::from_slice(vals, shape, &Device::Cpu)
        .expect("from_slice")
        .to_dtype(dtype)
        .expect("to_dtype")
}

fn gelu_ref(x: f32) -> f32 {
    let k_beta = 0.797_884_6f32;
    let inner = k_beta * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[test]
fn cpu_cat_and_index_select_and_embedding() {
    let dev = Device::Cpu;
    for dtype in [DType::F32, DType::BF16] {
        let a_vals = det(2 * 2 * 3, 2.0, 0.0);
        let b_vals = det(2 * 3 * 3, 2.0, 1.0);
        let a = make_tensor(&a_vals, (2, 2, 3), dtype);
        let b = make_tensor(&b_vals, (2, 3, 3), dtype);
        let c = Tensor::cat(&[&a, &b], 1).expect("cat");
        assert_eq!(c.dims(), &[2, 5, 3]);
        assert_eq!(c.dtype(), dtype);
        let ca = c.narrow(1, 0, 2).expect("na").contiguous().expect("cna");
        let cb = c.narrow(1, 2, 3).expect("nb").contiguous().expect("cnb");
        assert_eq!(to_f32_vec(&ca), to_f32_vec(&a));
        assert_eq!(to_f32_vec(&cb), to_f32_vec(&b));

        // index_select for I32, U32, I64
        let table_vals = det(8 * 4, 2.0, 0.0);
        let table = make_tensor(&table_vals, (8, 4), dtype);
        let tv = to_f32_vec(&table);

        let ids_i32 = Tensor::from_slice(&[2i32, 0, 7, 2], (2, 2), &dev).expect("i32");
        let ids_u32 = Tensor::from_slice(&[2u32, 0, 7, 2], (2, 2), &dev).expect("u32");
        let ids_i64 = Tensor::from_slice(&[2i64, 0, 7, 2], (2, 2), &dev).expect("i64");

        for ids in [&ids_i32, &ids_u32, &ids_i64] {
            let emb = Embedding::new(table.clone()).forward(ids).expect("emb");
            assert_eq!(emb.dims(), &[2, 2, 4]);
            let ev = to_f32_vec(&emb);
            assert_eq!(&ev[0..4], &tv[8..12]);
            assert_eq!(&ev[4..8], &tv[0..4]);
            assert_eq!(&ev[8..12], &tv[28..32]);
            assert_eq!(&ev[12..16], &tv[8..12]);
        }

        // Out of range indices must error
        let neg_id = Tensor::from_slice(&[-1i32], (1,), &dev).expect("neg");
        assert!(table.index_select(&neg_id, 0).is_err());
        let oob_id = Tensor::from_slice(&[8u32], (1,), &dev).expect("oob");
        assert!(table.index_select(&oob_id, 0).is_err());
        let oob_i64 = Tensor::from_slice(&[99i64], (1,), &dev).expect("oob64");
        assert!(table.index_select(&oob_i64, 0).is_err());
    }
}

#[test]
fn cpu_binary_affine_unary_clamp() {
    for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::BF16, 2e-2f32)] {
        let a_vals = det(2 * 3 * 4, 4.0, 0.0);
        let b_vals: Vec<f32> = det(4, 1.0, 1.5)
            .into_iter()
            .map(|v| if v.abs() < 0.2 { 0.5 } else { v })
            .collect();
        let a = make_tensor(&a_vals, (2, 3, 4), dtype);
        let b = make_tensor(&b_vals, (4,), dtype);
        let ar = to_f32_vec(&a);
        let br = to_f32_vec(&b);

        let add = to_f32_vec(&a.broadcast_add(&b).expect("add"));
        let sub = to_f32_vec(&a.broadcast_sub(&b).expect("sub"));
        let mul = to_f32_vec(&a.broadcast_mul(&b).expect("mul"));
        let div = to_f32_vec(&a.broadcast_div(&b).expect("div"));
        for i in 0..ar.len() {
            let bv = br[i % 4];
            assert!((add[i] - (ar[i] + bv)).abs() < tol);
            assert!((sub[i] - (ar[i] - bv)).abs() < tol);
            assert!((mul[i] - (ar[i] * bv)).abs() < tol);
            assert!((div[i] - (ar[i] / bv)).abs() < tol);
        }

        // Same-shape fast path (including parallel path)
        let big_n = 20_000usize;
        let big_a = make_tensor(&det(big_n, 2.0, 0.0), (big_n,), dtype);
        let big_b = make_tensor(&det(big_n, 2.0, 0.5), (big_n,), dtype);
        let big_out = to_f32_vec(&big_a.add(&big_b).expect("big add"));
        let big_ar = to_f32_vec(&big_a);
        let big_br = to_f32_vec(&big_b);
        assert!((big_out[0] - (big_ar[0] + big_br[0])).abs() < tol);
        assert!((big_out[big_n - 1] - (big_ar[big_n - 1] + big_br[big_n - 1])).abs() < tol);

        let aff = to_f32_vec(&a.affine(2.5, -0.3).expect("affine"));
        let exp_aff: Vec<f32> = ar.iter().map(|&v| v * 2.5 - 0.3).collect();
        assert!(max_diff(&aff, &exp_aff) < tol);

        // All 9 unary ops
        let silu = to_f32_vec(&a.silu().expect("silu"));
        let sigmoid = to_f32_vec(&a.sigmoid().expect("sigmoid"));
        let gelu = to_f32_vec(&a.gelu().expect("gelu"));
        let tanh = to_f32_vec(&a.tanh().expect("tanh"));
        let relu = to_f32_vec(&a.relu().expect("relu"));
        let exp = to_f32_vec(&a.exp().expect("exp"));
        let abs = to_f32_vec(&a.abs().expect("abs"));
        let neg = to_f32_vec(&a.neg().expect("neg"));
        let pos = make_tensor(
            &ar.iter().map(|v| v.abs() + 0.1).collect::<Vec<_>>(),
            (2, 3, 4),
            dtype,
        );
        let pos_r = to_f32_vec(&pos);
        let sqrt = to_f32_vec(&pos.sqrt().expect("sqrt"));

        assert!(
            max_diff(
                &silu,
                &ar.iter()
                    .map(|&v| v / (1.0 + (-v).exp()))
                    .collect::<Vec<_>>()
            ) < tol
        );
        assert!(
            max_diff(
                &sigmoid,
                &ar.iter()
                    .map(|&v| 1.0 / (1.0 + (-v).exp()))
                    .collect::<Vec<_>>()
            ) < tol
        );
        assert!(max_diff(&gelu, &ar.iter().map(|&v| gelu_ref(v)).collect::<Vec<_>>()) < tol);
        assert!(max_diff(&tanh, &ar.iter().map(|&v| v.tanh()).collect::<Vec<_>>()) < tol);
        assert!(max_diff(&relu, &ar.iter().map(|&v| v.max(0.0)).collect::<Vec<_>>()) < tol);
        assert!(max_diff(&exp, &ar.iter().map(|&v| v.exp()).collect::<Vec<_>>()) < tol * 4.0);
        assert!(max_diff(&sqrt, &pos_r.iter().map(|&v| v.sqrt()).collect::<Vec<_>>()) < tol);
        assert!(max_diff(&abs, &ar.iter().map(|&v| v.abs()).collect::<Vec<_>>()) < tol);
        assert!(max_diff(&neg, &ar.iter().map(|&v| -v).collect::<Vec<_>>()) < tol);

        let cl = to_f32_vec(&a.clamp(-0.5, 0.7).expect("clamp"));
        assert!(
            max_diff(
                &cl,
                &ar.iter().map(|&v| v.clamp(-0.5, 0.7)).collect::<Vec<_>>()
            ) < tol
        );
    }
}

#[test]
fn cpu_softmax_and_reduce() {
    for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::BF16, 2e-2f32)] {
        let vals = det(4 * 8, 4.0, 0.0);
        let x = make_tensor(&vals, (4, 8), dtype);
        let xr = to_f32_vec(&x);

        let sm = to_f32_vec(&x.softmax_last_dim().expect("softmax"));
        for r in 0..4 {
            let row = &sm[r * 8..(r + 1) * 8];
            let s: f32 = row.iter().sum();
            assert!((s - 1.0).abs() < tol, "row {r} sum={s}");
        }

        let sum = to_f32_vec(&x.sum_last_dim().expect("sum"));
        let mean = to_f32_vec(&x.mean_last_dim().expect("mean"));
        let mx = to_f32_vec(&x.max_last_dim().expect("max"));
        let mn = to_f32_vec(&x.min_last_dim().expect("min"));
        for r in 0..4 {
            let row = &xr[r * 8..(r + 1) * 8];
            let es: f32 = row.iter().sum();
            let em = es / 8.0;
            let ex = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let en = row.iter().copied().fold(f32::INFINITY, f32::min);
            assert!((sum[r] - es).abs() < tol * 2.0);
            assert!((mean[r] - em).abs() < tol);
            assert!((mx[r] - ex).abs() < tol);
            assert!((mn[r] - en).abs() < tol);
        }
    }
}

#[test]
fn cpu_matmul_and_linear() {
    for (dtype, tol) in [(DType::F32, 1e-4f32), (DType::BF16, 3e-2f32)] {
        // 2D matmul
        let (m, k, n) = (5, 7, 6);
        let a_vals = det(m * k, 1.5, 0.0);
        let b_vals = det(k * n, 1.5, 0.0);
        let a = make_tensor(&a_vals, (m, k), dtype);
        let b = make_tensor(&b_vals, (k, n), dtype);
        let ar = to_f32_vec(&a);
        let br = to_f32_vec(&b);
        let c = to_f32_vec(&a.matmul(&b).expect("matmul 2d"));
        let mut exp = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                for p in 0..k {
                    exp[i * n + j] += ar[i * k + p] * br[p * n + j];
                }
            }
        }
        assert!(max_diff(&c, &exp) < tol);

        // 3D broadcast batch matmul (batch_a=4 hits rayon path)
        let ba = make_tensor(&det(4 * 3 * 5, 1.0, 0.0), (4, 3, 5), dtype);
        let bb = make_tensor(&det(5 * 4, 1.0, 0.0), (1, 5, 4), dtype);
        let bc = ba.matmul(&bb).expect("matmul 3d bcast");
        assert_eq!(bc.dims(), &[4, 3, 4]);
        let bar = to_f32_vec(&ba);
        let bbr = to_f32_vec(&bb);
        let bcr = to_f32_vec(&bc);
        for bi in 0..4 {
            for i in 0..3 {
                for j in 0..4 {
                    let mut s = 0.0f32;
                    for p in 0..5 {
                        s += bar[bi * 15 + i * 5 + p] * bbr[p * 4 + j];
                    }
                    assert!((bcr[bi * 12 + i * 4 + j] - s).abs() < tol);
                }
            }
        }

        // Linear with and without bias
        let x_vals = det(2 * 3 * k, 1.0, 0.0);
        let w_vals = det(n * k, 1.0, 0.0);
        let bias_vals = det(n, 0.5, 0.2);
        let x = make_tensor(&x_vals, (2, 3, k), dtype);
        let w = make_tensor(&w_vals, (n, k), dtype);
        let bias = make_tensor(&bias_vals, (n,), dtype);
        let xr = to_f32_vec(&x);
        let wr = to_f32_vec(&w);
        let bias_r = to_f32_vec(&bias);

        let y_nobias = Linear::new(w.clone(), None)
            .forward(&x)
            .expect("lin nobias");
        assert_eq!(y_nobias.dims(), &[2, 3, n]);
        let y_bias = Linear::new(w, Some(bias)).forward(&x).expect("lin bias");
        let y0 = to_f32_vec(&y_nobias);
        let y1 = to_f32_vec(&y_bias);
        for i in 0..6 {
            for j in 0..n {
                let mut s = 0.0f32;
                for p in 0..k {
                    s += xr[i * k + p] * wr[j * k + p];
                }
                assert!((y0[i * n + j] - s).abs() < tol);
                assert!((y1[i * n + j] - (s + bias_r[j])).abs() < tol);
            }
        }
    }
}

#[test]
fn cpu_norms() {
    for (dtype, tol) in [(DType::F32, 1e-5f32), (DType::BF16, 2e-2f32)] {
        let (rows, d) = (4, 8);
        let x = make_tensor(&det(rows * d, 3.0, 0.5), (rows, d), dtype);
        let w = make_tensor(&det(d, 0.5, 1.0), (d,), dtype);
        let b = make_tensor(&det(d, 0.3, -0.1), (d,), dtype);
        let xr = to_f32_vec(&x);
        let wr = to_f32_vec(&w);
        let br = to_f32_vec(&b);

        // RmsNorm
        let rms = to_f32_vec(&RmsNorm::new(w.clone(), 1e-6).forward(&x).expect("rms"));
        for r in 0..rows {
            let row = &xr[r * d..(r + 1) * d];
            let inv = (row.iter().map(|v| v * v).sum::<f32>() / d as f32 + 1e-6)
                .sqrt()
                .recip();
            for c in 0..d {
                assert!((rms[r * d + c] - row[c] * inv * wr[c]).abs() < tol);
            }
        }

        // LayerNorm (with and without weight/bias)
        let ln_plain = to_f32_vec(&LayerNorm::new(None, None, 1e-5).forward(&x).expect("ln0"));
        let ln_aff = to_f32_vec(
            &LayerNorm::new(Some(w.clone()), Some(b.clone()), 1e-5)
                .forward(&x)
                .expect("ln1"),
        );
        for r in 0..rows {
            let row = &xr[r * d..(r + 1) * d];
            let mean: f32 = row.iter().sum::<f32>() / d as f32;
            let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / d as f32;
            let inv = (var + 1e-5).sqrt().recip();
            for c in 0..d {
                let norm = (row[c] - mean) * inv;
                assert!((ln_plain[r * d + c] - norm).abs() < tol);
                assert!((ln_aff[r * d + c] - (norm * wr[c] + br[c])).abs() < tol);
            }
        }

        // GroupNorm (with and without weight/bias)
        let gn_in = make_tensor(&det(2 * 4 * 2 * 3, 2.0, 0.3), (2, 4, 2, 3), dtype);
        let gn_w = make_tensor(&det(4, 0.5, 1.0), (4,), dtype);
        let gn_b = make_tensor(&det(4, 0.2, 0.1), (4,), dtype);
        let gn0 = to_f32_vec(
            &GroupNorm::new(None, None, 2, 4, 1e-5)
                .expect("gn0 new")
                .forward(&gn_in)
                .expect("gn0"),
        );
        let gn1 = to_f32_vec(
            &GroupNorm::new(Some(gn_w), Some(gn_b), 2, 4, 1e-5)
                .expect("gn1 new")
                .forward(&gn_in)
                .expect("gn1"),
        );
        assert_eq!(gn0.len(), 2 * 4 * 6);
        assert_eq!(gn1.len(), 2 * 4 * 6);
        let g0_mean: f32 = gn0[0..12].iter().sum::<f32>() / 12.0;
        assert!(g0_mean.abs() < tol);
    }
}

#[test]
fn cpu_host_bytes_mut_and_borrowed_guard() {
    let t = Tensor::zeros((4,), DType::F32, &Device::Cpu).expect("zeros");
    let p_ro = t.host_ptr().expect("host_ptr");
    assert!(!p_ro.is_null());

    // SAFETY: No other reference to `t`'s storage is alive during this write.
    unsafe {
        let dst = t.host_bytes_mut().expect("host_bytes_mut");
        for (i, chunk) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *chunk = ((i + 1) as f32).to_ne_bytes();
        }
    }
    assert_eq!(t.to_vec1::<f32>().expect("vec"), vec![1.0, 2.0, 3.0, 4.0]);

    // Borrowed CPU buffer must reject mutable access.
    let backing = Arc::new(vec![0u8; 8]);
    let ptr = backing.as_ptr();
    // SAFETY: `backing` stays alive for the lifetime of `borrowed` via `Arc`.
    let borrowed = unsafe {
        Tensor::from_raw_cpu_borrowed(
            ptr,
            backing.len(),
            Layout::contiguous(Shape::from_dims(&[4])),
            DType::BF16,
            backing,
        )
    };
    assert_eq!(borrowed.host_bytes().expect("ro").len(), 8);
    // SAFETY: Checking that `host_bytes_mut` rejects borrowed buffers without mutating memory.
    assert!(unsafe { borrowed.host_bytes_mut() }.is_err());

    // Ensure BF16 roundtrip sanity
    let bf = Tensor::from_slice(
        &[bf16::from_f32(1.5), bf16::from_f32(-2.0)],
        (2,),
        &Device::Cpu,
    )
    .expect("bf");
    assert_eq!(to_f32_vec(&bf), vec![1.5, -2.0]);
}
