use anima_tensor::{Result, Tensor};
use half::bf16;

pub(crate) fn copy_tensor_inplace(dst: &Tensor, src: &Tensor) -> Result<()> {
    let src_bytes = src.host_bytes()?;
    // SAFETY: Caller provides exclusive logical ownership of `dst`, distinct from `src`.
    let dst_bytes = unsafe { dst.host_bytes_mut()? };
    dst_bytes.copy_from_slice(src_bytes);
    Ok(())
}

pub(crate) fn copy_f32_to_bf16(dst_bf16: &Tensor, src_f32: &Tensor) -> Result<()> {
    let src_bytes = src_f32.host_bytes()?;
    // SAFETY: Caller provides exclusive logical ownership of `dst_bf16`, distinct from `src_f32`.
    let dst_bytes = unsafe { dst_bf16.host_bytes_mut()? };
    for (dc, sc) in dst_bytes
        .as_chunks_mut::<2>()
        .0
        .iter_mut()
        .zip(src_bytes.as_chunks::<4>().0.iter())
    {
        *dc = bf16::from_f32(f32::from_ne_bytes(*sc)).to_ne_bytes();
    }
    Ok(())
}

pub(crate) fn fill_scalar_bf16(dst: &Tensor, val: f32) -> Result<()> {
    let bits = bf16::from_f32(val).to_ne_bytes();
    // SAFETY: Caller provides exclusive logical ownership of `dst`.
    let dst_bytes = unsafe { dst.host_bytes_mut()? };
    for dc in dst_bytes.as_chunks_mut::<2>().0.iter_mut() {
        *dc = bits;
    }
    Ok(())
}

pub(crate) fn fill_scalar_f32(dst: &Tensor, val: f32) -> Result<()> {
    let bits = val.to_ne_bytes();
    // SAFETY: Caller provides exclusive logical ownership of `dst`.
    let dst_bytes = unsafe { dst.host_bytes_mut()? };
    for dc in dst_bytes.as_chunks_mut::<4>().0.iter_mut() {
        *dc = bits;
    }
    Ok(())
}
