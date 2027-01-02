use anima_tensor::{DType, Device, Layout, Shape, Tensor};
use half::{bf16, f16};

#[test]
fn dtype_sizes_and_flags() {
    assert_eq!(DType::F32.bits(), 32);
    assert_eq!(DType::F32.size_in_bytes(), Some(4));
    assert_eq!(DType::BF16.size_in_bytes(), Some(2));
    assert_eq!(DType::F16.size_in_bytes(), Some(2));
    assert_eq!(DType::U8.size_in_bytes(), Some(1));
    assert_eq!(DType::I8.size_in_bytes(), Some(1));
    assert_eq!(DType::I32.size_in_bytes(), Some(4));
    assert_eq!(DType::I64.size_in_bytes(), Some(8));
    assert_eq!(DType::U32.size_in_bytes(), Some(4));
    assert_eq!(DType::FP8E4M3.size_in_bytes(), Some(1));
    assert_eq!(DType::FP4E2M1.size_in_bytes(), None);

    assert_eq!(DType::FP4E2M1.byte_len(1), 1);
    assert_eq!(DType::FP4E2M1.byte_len(2), 1);
    assert_eq!(DType::FP4E2M1.byte_len(3), 2);
    assert_eq!(DType::FP4E2M1.byte_len(16), 8);
    assert!(DType::FP8E4M3.is_quantized());
    assert!(DType::FP4E2M1.is_quantized());
    assert!(!DType::BF16.is_quantized());
    assert!(DType::BF16.is_float());
}

#[test]
fn layout_views_zero_copy() {
    let layout = Layout::contiguous(Shape::from((2, 3, 4)));
    assert!(layout.is_contiguous());
    assert_eq!(layout.strides(), &[12, 4, 1]);

    let narrowed = layout.narrow(1, 1, 2).expect("narrow");
    assert_eq!(narrowed.dims(), &[2, 2, 4]);
    assert_eq!(narrowed.offset_elems(), 4);
    assert!(!narrowed.is_contiguous());

    let transposed = layout.transpose(1, 2).expect("transpose");
    assert_eq!(transposed.dims(), &[2, 4, 3]);
    assert_eq!(transposed.strides(), &[12, 1, 4]);
    assert!(!transposed.is_contiguous());

    let permuted = layout.permute(&[2, 0, 1]).expect("permute");
    assert_eq!(permuted.dims(), &[4, 2, 3]);
    assert_eq!(permuted.strides(), &[1, 12, 4]);

    let reshaped = layout.reshape(Shape::from((6, 4))).expect("reshape");
    assert_eq!(reshaped.dims(), &[6, 4]);
    assert!(reshaped.is_contiguous());

    let unsqueezed = reshaped.unsqueeze(1).expect("unsqueeze");
    assert_eq!(unsqueezed.dims(), &[6, 1, 4]);
    let squeezed = unsqueezed.squeeze(1).expect("squeeze");
    assert_eq!(squeezed.dims(), &[6, 4]);
}

#[test]
fn cpu_from_slice_and_views() {
    let data: Vec<f32> = (0..12).map(|i| i as f32).collect();
    let t = Tensor::from_slice(&data, (3, 4), &Device::Cpu).expect("from_slice");
    assert_eq!(t.to_vec1::<f32>().expect("to_vec1"), data);

    let sub = t
        .narrow(0, 1, 2)
        .expect("narrow")
        .narrow(1, 2, 2)
        .expect("narrow2");
    assert_eq!(sub.dims(), &[2, 2]);
    assert_eq!(
        sub.to_vec1::<f32>().expect("sub to_vec1"),
        vec![6.0, 7.0, 10.0, 11.0]
    );

    let tr = t.transpose(0, 1).expect("transpose");
    assert_eq!(
        tr.to_vec1::<f32>().expect("tr to_vec1"),
        vec![0.0, 4.0, 8.0, 1.0, 5.0, 9.0, 2.0, 6.0, 10.0, 3.0, 7.0, 11.0]
    );

    let bdata: Vec<bf16> = vec![bf16::from_f32(1.0), bf16::from_f32(-2.5)];
    let bt = Tensor::from_slice(&bdata, 2, &Device::Cpu).expect("bf16");
    assert_eq!(bt.to_vec1::<bf16>().expect("bf16 out"), bdata);

    let hdata: Vec<f16> = vec![f16::from_f32(0.5), f16::from_f32(3.25)];
    let ht = Tensor::from_slice(&hdata, 2, &Device::Cpu).expect("f16");
    assert_eq!(ht.to_vec1::<f16>().expect("f16 out"), hdata);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_roundtrip_pinned_async_and_mempool() {
    let dev = Device::new_cuda(0).expect("cuda device 0");
    let ctx = dev.cuda_context().expect("cuda ctx");

    let z = Tensor::zeros((2, 4), DType::F32, &dev).expect("zeros");
    assert_eq!(z.to_vec1::<f32>().expect("z vec"), vec![0.0; 8]);

    let data: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
    let gpu = Tensor::from_slice(&data, (4, 4), &dev).expect("gpu from_slice");
    assert_eq!(gpu.to_vec1::<f32>().expect("gpu roundtrip"), data);

    // Narrow offset check
    let base_ptr = gpu.cuda_ptr().expect("base ptr") as usize;
    let sub = gpu.narrow(0, 2, 2).expect("narrow rows");
    let sub_ptr = sub.cuda_ptr().expect("sub ptr") as usize;
    assert_eq!(sub_ptr - base_ptr, 2 * 4 * std::mem::size_of::<f32>());
    assert_eq!(sub.to_vec1::<f32>().expect("sub vec"), data[8..16].to_vec());

    // Pinned async H2D transfer
    let pinned_zero = Tensor::zeros_pinned((2, 3), DType::BF16).expect("zeros_pinned");
    assert!(pinned_zero.is_pinned());
    let pinned = Tensor::from_slice(&data, (4, 4), &Device::Cpu)
        .expect("cpu")
        .to_pinned()
        .expect("to_pinned");
    assert!(pinned.is_pinned());
    let gpu_async = pinned.to_device_async(&dev).expect("to_device_async");
    ctx.copy_commit().expect("copy_commit");
    ctx.compute_wait_copy().expect("compute_wait_copy");
    assert_eq!(gpu_async.to_vec1::<f32>().expect("async roundtrip"), data);

    // Mempool stats & trim
    let (_used, _reserved) = ctx.mempool_stats().expect("mempool_stats");
    drop(gpu_async);
    drop(sub);
    drop(gpu);
    drop(z);
    ctx.mempool_trim(0).expect("mempool_trim");
}
