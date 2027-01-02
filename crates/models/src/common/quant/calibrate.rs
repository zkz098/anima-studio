use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::path::Path;

use anyhow::{Context, Result, bail};
use candle_core::{DType, Tensor};
use memmap2::MmapOptions;
use safetensors::{Dtype as StDtype, SafeTensors, View};

/// Default block-diagonal Hessian tile width used by GPTQ calibration.
pub const HESSIAN_TILE: usize = 128;

/// Accumulated activation second-order statistics for a single linear layer.
#[derive(Debug, Clone)]
pub struct LayerCalibration {
    pub in_features: usize,
    pub tile_size: usize,
    pub n_samples: u64,
    pub diag_sum_sq: Vec<f64>,
    /// Flat `[n_tiles, tile_size, tile_size]` sum of outer products `X_tile^T X_tile`.
    pub tile_h: Vec<f64>,
}

impl LayerCalibration {
    pub fn new(in_features: usize) -> Self {
        let tile_size = if in_features >= HESSIAN_TILE && in_features.is_multiple_of(HESSIAN_TILE) {
            HESSIAN_TILE
        } else if in_features > 0 && in_features <= HESSIAN_TILE && in_features.is_multiple_of(16) {
            in_features
        } else {
            0
        };
        let n_tiles = in_features.checked_div(tile_size).unwrap_or(0);
        Self {
            in_features,
            tile_size,
            n_samples: 0,
            diag_sum_sq: vec![0.0; in_features],
            tile_h: vec![0.0; n_tiles * tile_size * tile_size],
        }
    }

    pub fn from_native_tensor(x: &anima_tensor::Tensor) -> Result<Self> {
        let dims = x.dims();
        let k = *dims.last().context("calibration tensor has rank 0")?;
        let n: usize = dims[..dims.len() - 1].iter().product();
        if n == 0 || k == 0 {
            bail!("calibration tensor must be non-empty, got shape {dims:?}");
        }
        let mut cal = Self::new(k);
        cal.accumulate_native_tensor(x)?;
        Ok(cal)
    }

    pub fn accumulate_native_tensor(&mut self, x: &anima_tensor::Tensor) -> Result<()> {
        let dims = x.dims();
        let k = *dims.last().context("calibration tensor has rank 0")?;
        let n: usize = dims[..dims.len() - 1].iter().product();
        if n == 0 {
            return Ok(());
        }
        let data = x
            .contiguous()?
            .to_dtype(anima_tensor::DType::F32)?
            .to_vec1::<f32>()?;
        self.accumulate_f32_slice(&data, n, k)
    }

    /// Accumulate `[n, k]` row-major F32 activations without requiring Candle.
    pub fn accumulate_f32_slice(&mut self, data: &[f32], n: usize, k: usize) -> Result<()> {
        if k != self.in_features {
            bail!(
                "calibration feature mismatch: expected {}, got {k}",
                self.in_features
            );
        }
        if data.len() != n * k {
            bail!(
                "calibration slice length mismatch: expected {}, got {}",
                n * k,
                data.len()
            );
        }
        if n == 0 {
            return Ok(());
        }
        for row in data.chunks_exact(k) {
            for (dst, &v) in self.diag_sum_sq.iter_mut().zip(row.iter()) {
                let vf = v as f64;
                *dst += vf * vf;
            }
        }
        if let Some(n_tiles) = k.checked_div(self.tile_size) {
            let ts = self.tile_size;
            let t2 = ts * ts;
            for row in data.chunks_exact(k) {
                for t in 0..n_tiles {
                    let xr = &row[t * ts..(t + 1) * ts];
                    let h = &mut self.tile_h[t * t2..(t + 1) * t2];
                    for r in 0..ts {
                        let a = xr[r] as f64;
                        let h_row = &mut h[r * ts..(r + 1) * ts];
                        for (dst, &b) in h_row.iter_mut().zip(xr.iter()) {
                            *dst += a * (b as f64);
                        }
                    }
                }
            }
        }
        self.n_samples += n as u64;
        Ok(())
    }

    pub fn from_tensor(x: &Tensor) -> Result<Self> {
        let dims = x.dims();
        let k = *dims.last().context("calibration tensor has rank 0")?;
        let n: usize = dims[..dims.len() - 1].iter().product();
        if n == 0 || k == 0 {
            bail!("calibration tensor must be non-empty, got shape {dims:?}");
        }
        let mut cal = Self::new(k);
        cal.accumulate_tensor(x)?;
        Ok(cal)
    }

    pub fn accumulate_tensor(&mut self, x: &Tensor) -> Result<()> {
        let dims = x.dims();
        let k = *dims.last().context("calibration tensor has rank 0")?;
        if k != self.in_features {
            bail!(
                "calibration feature mismatch: expected {}, got {k}",
                self.in_features
            );
        }
        let n: usize = dims[..dims.len() - 1].iter().product();
        if n == 0 {
            return Ok(());
        }
        let x2 = x.reshape((n, k))?.to_dtype(DType::F32)?;
        let diag = x2.sqr()?.sum(0)?.to_vec1::<f32>()?;
        for (dst, v) in self.diag_sum_sq.iter_mut().zip(diag.iter()) {
            *dst += *v as f64;
        }
        if let Some(n_tiles) = k.checked_div(self.tile_size) {
            let xt = x2
                .reshape((n, n_tiles, self.tile_size))?
                .transpose(0, 1)?
                .contiguous()?;
            let h_tiles = xt
                .transpose(1, 2)?
                .contiguous()?
                .matmul(&xt)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            for (dst, v) in self.tile_h.iter_mut().zip(h_tiles.iter()) {
                *dst += *v as f64;
            }
        }
        self.n_samples += n as u64;
        Ok(())
    }

    pub fn merge_from(&mut self, other: &Self) -> Result<()> {
        if self.in_features != other.in_features || self.tile_size != other.tile_size {
            bail!(
                "cannot merge calibration stats: ({}, {}) vs ({}, {})",
                self.in_features,
                self.tile_size,
                other.in_features,
                other.tile_size
            );
        }
        self.n_samples += other.n_samples;
        for (dst, src) in self.diag_sum_sq.iter_mut().zip(other.diag_sum_sq.iter()) {
            *dst += *src;
        }
        for (dst, src) in self.tile_h.iter_mut().zip(other.tile_h.iter()) {
            *dst += *src;
        }
        Ok(())
    }

    pub fn channel_rms_sq(&self) -> Vec<f32> {
        let inv = if self.n_samples > 0 {
            1.0 / (self.n_samples as f64)
        } else {
            1.0
        };
        self.diag_sum_sq.iter().map(|&v| (v * inv) as f32).collect()
    }

    pub fn n_tiles(&self) -> usize {
        self.in_features.checked_div(self.tile_size).unwrap_or(0)
    }

    pub fn normalized_tile_h(&self, tile_idx: usize) -> Vec<f64> {
        let t2 = self.tile_size * self.tile_size;
        let inv = if self.n_samples > 0 {
            1.0 / (self.n_samples as f64)
        } else {
            1.0
        };
        self.tile_h[tile_idx * t2..(tile_idx + 1) * t2]
            .iter()
            .map(|&v| v * inv)
            .collect()
    }
}

struct OwnedBytes {
    dtype: StDtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

impl View for OwnedBytes {
    fn dtype(&self) -> StDtype {
        self.dtype
    }
    fn shape(&self) -> &[usize] {
        &self.shape
    }
    fn data(&self) -> Cow<'_, [u8]> {
        Cow::Borrowed(&self.data)
    }
    fn data_len(&self) -> usize {
        self.data.len()
    }
}

fn strip_known_prefix(s: &str) -> &str {
    s.strip_prefix("net.")
        .or_else(|| s.strip_prefix("model.diffusion_model."))
        .unwrap_or(s)
}

/// Collection of per-layer activation statistics persisted as `.safetensors`.
#[derive(Debug, Clone, Default)]
pub struct CalibrationDataset {
    pub layers: HashMap<String, LayerCalibration>,
}

impl CalibrationDataset {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, layer_base: &str, x: &Tensor) -> Result<()> {
        let k = *x.dims().last().context("calibration tensor has rank 0")?;
        let entry = self
            .layers
            .entry(layer_base.to_string())
            .or_insert_with(|| LayerCalibration::new(k));
        entry.accumulate_tensor(x)
    }

    /// Compute GPU second-order stats once for `x` and merge into every key in `layer_bases`.
    pub fn record_shared(&mut self, layer_bases: &[&str], x: &Tensor) -> Result<()> {
        if layer_bases.is_empty() {
            return Ok(());
        }
        let stats = LayerCalibration::from_tensor(x)?;
        for &key in layer_bases {
            match self.layers.get_mut(key) {
                Some(existing) => existing.merge_from(&stats)?,
                None => {
                    self.layers.insert(key.to_string(), stats.clone());
                }
            }
        }
        Ok(())
    }

    pub fn lookup(&self, base: &str) -> Option<&LayerCalibration> {
        if let Some(v) = self.layers.get(base) {
            return Some(v);
        }
        let target = strip_known_prefix(base);
        self.layers
            .iter()
            .find(|(k, _)| strip_known_prefix(k) == target)
            .map(|(_, v)| v)
    }

    pub fn save_safetensors(&self, path: &Path) -> Result<()> {
        let mut tensors: BTreeMap<String, OwnedBytes> = BTreeMap::new();
        for (name, cal) in &self.layers {
            let mut diag_bytes = Vec::with_capacity(cal.diag_sum_sq.len() * 4);
            for &v in &cal.diag_sum_sq {
                diag_bytes.extend_from_slice(&(v as f32).to_le_bytes());
            }
            tensors.insert(
                format!("{name}.diag"),
                OwnedBytes {
                    dtype: StDtype::F32,
                    shape: vec![cal.in_features],
                    data: diag_bytes,
                },
            );
            tensors.insert(
                format!("{name}.n_samples"),
                OwnedBytes {
                    dtype: StDtype::I64,
                    shape: vec![1],
                    data: (cal.n_samples as i64).to_le_bytes().to_vec(),
                },
            );
            if cal.tile_size > 0 {
                let mut h_bytes = Vec::with_capacity(cal.tile_h.len() * 4);
                for &v in &cal.tile_h {
                    h_bytes.extend_from_slice(&(v as f32).to_le_bytes());
                }
                tensors.insert(
                    format!("{name}.tile_h"),
                    OwnedBytes {
                        dtype: StDtype::F32,
                        shape: vec![cal.n_tiles(), cal.tile_size, cal.tile_size],
                        data: h_bytes,
                    },
                );
            }
        }
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        safetensors::tensor::serialize_to_file(tensors, None, path)
            .with_context(|| format!("failed to write calibration file {}", path.display()))
    }

    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let file = File::open(path)
            .with_context(|| format!("failed to open calibration file {}", path.display()))?;
        // SAFETY: read-only memory mapping of local safetensors file.
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .with_context(|| format!("failed to deserialize calibration {}", path.display()))?;
        let bases: HashSet<String> = st
            .names()
            .into_iter()
            .filter_map(|n| n.strip_suffix(".diag").map(str::to_string))
            .collect();
        let mut layers = HashMap::with_capacity(bases.len());
        for base in bases {
            let dv = st.tensor(&format!("{base}.diag"))?;
            let diag_sum_sq: Vec<f64> = dv
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&c| f32::from_le_bytes(c) as f64)
                .collect();
            let in_features = diag_sum_sq.len();
            let nv = st.tensor(&format!("{base}.n_samples"))?;
            let nb: [u8; 8] = nv
                .data()
                .try_into()
                .context("n_samples tensor is not 8 bytes")?;
            let n_samples = i64::from_le_bytes(nb).max(0) as u64;
            let (tile_size, tile_h) = match st.tensor(&format!("{base}.tile_h")) {
                Ok(hv) if hv.shape().len() == 3 => {
                    let ts = hv.shape()[1];
                    let data = hv
                        .data()
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&c| f32::from_le_bytes(c) as f64)
                        .collect();
                    (ts, data)
                }
                _ => (0, Vec::new()),
            };
            layers.insert(
                base,
                LayerCalibration {
                    in_features,
                    tile_size,
                    n_samples,
                    diag_sum_sq,
                    tile_h,
                },
            );
        }
        Ok(Self { layers })
    }
}
