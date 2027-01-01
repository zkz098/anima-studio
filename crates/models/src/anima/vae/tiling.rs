use anima_core::TilingConfig;
use candle_core::{DType, Device, Tensor};

use super::Wan21VaeDecoder;

pub(super) fn tile_positions(len: usize, tile: usize, stride: usize) -> Vec<usize> {
    let mut positions = Vec::new();
    let mut pos = 0usize;
    loop {
        positions.push(pos);
        if pos + tile >= len {
            break;
        }
        pos = (pos + stride).min(len - tile);
    }
    positions
}

pub(super) fn feather_weights_1d(
    len: usize,
    has_start: bool,
    has_end: bool,
    feather: usize,
) -> Vec<f32> {
    let f = feather as f32;
    (0..len)
        .map(|d| {
            if has_start && d < feather {
                (d as f32 + 0.5) / f
            } else if has_end && d >= len - feather {
                ((len - 1 - d) as f32 + 0.5) / f
            } else {
                1.0
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn blend_tile_cpu(
    accum: &mut [f32],
    weight_sum: &mut [f32],
    tile_rgb: &[f32],
    wy: &[f32],
    wx: &[f32],
    b: usize,
    out_h: usize,
    out_w: usize,
    gy: usize,
    gx: usize,
) {
    let oh = wy.len();
    let ow = wx.len();
    for (dy, &wy_val) in wy.iter().enumerate() {
        let row = gy + dy;
        for (dx, &wx_val) in wx.iter().enumerate() {
            let w = wy_val * wx_val;
            let col = gx + dx;
            weight_sum[row * out_w + col] += w;
            for bi in 0..b {
                for ci in 0..3 {
                    let src = ((bi * 3 + ci) * oh + dy) * ow + dx;
                    let dst = ((bi * 3 + ci) * out_h + row) * out_w + col;
                    accum[dst] += tile_rgb[src] * w;
                }
            }
        }
    }
}

impl Wan21VaeDecoder {
    /// Fast zero-padding tiled decode accumulating directly into NHWC F32 buffers on GPU.
    pub(super) fn decode_tiled_nhwc_accum(
        &self,
        z4: &Tensor,
        cfg: TilingConfig,
    ) -> candle_core::Result<(Tensor, Tensor)> {
        let (b, _c, lh, lw) = z4.dims4()?;
        let tile_lat = (cfg.tile_size / 8).max(16);
        let overlap_lat = (cfg.overlap / 8).min(tile_lat / 4).max(2);
        let stride_lat = tile_lat - overlap_lat;
        let out_h = lh * 8;
        let out_w = lw * 8;
        let feather = overlap_lat * 8;

        let ys = tile_positions(lh, tile_lat, stride_lat);
        let xs = tile_positions(lw, tile_lat, stride_lat);

        let accum = Tensor::zeros((b, out_h, out_w, 3), DType::F32, &self.device)?;
        let weight_sum = Tensor::zeros((out_h, out_w), DType::F32, &self.device)?;

        for &ty in &ys {
            let th = tile_lat.min(lh - ty);
            let gy = ty * 8;
            for &tx in &xs {
                let tw = tile_lat.min(lw - tx);
                let gx = tx * 8;
                let tile_z = z4.narrow(2, ty, th)?.narrow(3, tx, tw)?.contiguous()?;
                let tile_nhwc = self.decode_raw_4d_nhwc(&tile_z)?;
                anima_cuda_ops::vae_tile_scatter_add_nhwc_bf16(
                    &tile_nhwc,
                    &accum,
                    &weight_sum,
                    gy,
                    gx,
                    feather,
                    ty > 0,
                    ty + th < lh,
                    tx > 0,
                    tx + tw < lw,
                )?;
            }
        }
        Ok((accum, weight_sum))
    }

    pub(super) fn decode_tiled(
        &self,
        z4: &Tensor,
        cfg: TilingConfig,
    ) -> candle_core::Result<Tensor> {
        let (b, _c, lh, lw) = z4.dims4()?;
        let tile_lat = (cfg.tile_size / 8).max(16);
        let overlap_lat = (cfg.overlap / 8).min(tile_lat / 4).max(2);

        if lh <= tile_lat && lw <= tile_lat {
            return self.decode_raw_4d(z4);
        }

        let stride_lat = tile_lat - overlap_lat;
        let feather = overlap_lat * 8;
        let ys = tile_positions(lh, tile_lat, stride_lat);
        let xs = tile_positions(lw, tile_lat, stride_lat);

        if self.device.is_cuda() {
            self.decode_tiled_cuda(z4, b, lh, lw, tile_lat, feather, &ys, &xs)
        } else {
            self.decode_tiled_cpu(z4, b, lh, lw, tile_lat, feather, &ys, &xs)
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tiled_cuda(
        &self,
        z4: &Tensor,
        b: usize,
        lh: usize,
        lw: usize,
        tile_lat: usize,
        feather: usize,
        ys: &[usize],
        xs: &[usize],
    ) -> candle_core::Result<Tensor> {
        let out_h = lh * 8;
        let out_w = lw * 8;
        if anima_cuda_ops::cuda_available() && self.dtype == DType::BF16 {
            let accum = Tensor::zeros((b, 3, out_h, out_w), DType::F32, &self.device)?;
            let weight_sum = Tensor::zeros((out_h, out_w), DType::F32, &self.device)?;
            for &ty in ys {
                let th = tile_lat.min(lh - ty);
                let gy = ty * 8;
                for &tx in xs {
                    let tw = tile_lat.min(lw - tx);
                    let gx = tx * 8;
                    let tile_z = z4.narrow(2, ty, th)?.narrow(3, tx, tw)?.contiguous()?;
                    let tile_rgb = self.decode_raw_4d(&tile_z)?;
                    anima_cuda_ops::vae_tile_scatter_add_nchw_bf16(
                        &tile_rgb,
                        &accum,
                        &weight_sum,
                        gy,
                        gx,
                        feather,
                        ty > 0,
                        ty + th < lh,
                        tx > 0,
                        tx + tw < lw,
                    )?;
                }
            }
            anima_cuda_ops::vae_accum_nchw_f32_normalize_inplace(&accum, &weight_sum)?;
            return accum.to_dtype(self.dtype);
        }

        let mut accum = Tensor::zeros((b, 3, out_h, out_w), DType::F32, &self.device)?;
        let mut weight_sum = Tensor::zeros((1, 1, out_h, out_w), DType::F32, &self.device)?;

        for &ty in ys {
            let th = tile_lat.min(lh - ty);
            let oh = th * 8;
            let gy = ty * 8;
            let wy_vec = feather_weights_1d(oh, ty > 0, ty + th < lh, feather);
            let wy = Tensor::from_vec(wy_vec, (1, 1, oh, 1), &self.device)?;
            for &tx in xs {
                let tw = tile_lat.min(lw - tx);
                let ow = tw * 8;
                let gx = tx * 8;
                let wx_vec = feather_weights_1d(ow, tx > 0, tx + tw < lw, feather);
                let wx = Tensor::from_vec(wx_vec, (1, 1, 1, ow), &self.device)?;
                let w_tile = wy.broadcast_mul(&wx)?;

                let tile_z = z4.narrow(2, ty, th)?.narrow(3, tx, tw)?.contiguous()?;
                let tile_rgb = self.decode_raw_4d(&tile_z)?.to_dtype(DType::F32)?;
                let w_tile_rgb = tile_rgb.broadcast_mul(&w_tile)?;

                let padded_rgb = w_tile_rgb
                    .pad_with_zeros(2, gy, out_h - gy - oh)?
                    .pad_with_zeros(3, gx, out_w - gx - ow)?;
                let padded_w = w_tile
                    .pad_with_zeros(2, gy, out_h - gy - oh)?
                    .pad_with_zeros(3, gx, out_w - gx - ow)?;
                accum = (accum + padded_rgb)?;
                weight_sum = (weight_sum + padded_w)?;
            }
        }
        let ws = weight_sum.clamp(1e-6f32, f32::MAX)?;
        accum.broadcast_div(&ws)?.to_dtype(self.dtype)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_tiled_cpu(
        &self,
        z4: &Tensor,
        b: usize,
        lh: usize,
        lw: usize,
        tile_lat: usize,
        feather: usize,
        ys: &[usize],
        xs: &[usize],
    ) -> candle_core::Result<Tensor> {
        let out_h = lh * 8;
        let out_w = lw * 8;
        let mut accum = vec![0.0f32; b * 3 * out_h * out_w];
        let mut weight_sum = vec![0.0f32; out_h * out_w];

        for &ty in ys {
            let th = tile_lat.min(lh - ty);
            let wy = feather_weights_1d(th * 8, ty > 0, ty + th < lh, feather);
            for &tx in xs {
                let tw = tile_lat.min(lw - tx);
                let wx = feather_weights_1d(tw * 8, tx > 0, tx + tw < lw, feather);
                let tile_z = z4.narrow(2, ty, th)?.narrow(3, tx, tw)?.contiguous()?;
                let tile_rgb = self
                    .decode_raw_4d(&tile_z)?
                    .to_dtype(DType::F32)?
                    .to_device(&Device::Cpu)?
                    .flatten_all()?
                    .to_vec1::<f32>()?;
                blend_tile_cpu(
                    &mut accum,
                    &mut weight_sum,
                    &tile_rgb,
                    &wy,
                    &wx,
                    b,
                    out_h,
                    out_w,
                    ty * 8,
                    tx * 8,
                );
            }
        }

        for bi in 0..b {
            for ci in 0..3 {
                let base = (bi * 3 + ci) * out_h * out_w;
                for i in 0..(out_h * out_w) {
                    accum[base + i] /= weight_sum[i].max(1e-6);
                }
            }
        }

        Tensor::from_vec(accum, (b, 3, out_h, out_w), &Device::Cpu)
    }
}
