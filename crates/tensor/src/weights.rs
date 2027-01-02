use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use foldhash::HashMap;
use memmap2::Mmap;
use safetensors::{Dtype as StDtype, SafeTensors};

use crate::device::Device;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::shape::Shape;
use crate::tensor::Tensor;

pub fn from_safetensors_dtype(dt: StDtype) -> Result<DType> {
    match dt {
        StDtype::F32 => Ok(DType::F32),
        StDtype::F16 => Ok(DType::F16),
        StDtype::BF16 => Ok(DType::BF16),
        StDtype::U8 => Ok(DType::U8),
        StDtype::I8 => Ok(DType::I8),
        StDtype::I32 => Ok(DType::I32),
        StDtype::I64 => Ok(DType::I64),
        StDtype::U32 => Ok(DType::U32),
        StDtype::F8_E4M3 => Ok(DType::FP8E4M3),
        other => Err(Error::Unsupported(format!(
            "unsupported safetensors dtype: {other:?}"
        ))),
    }
}

enum StoreBacking {
    Mmap(Vec<Mmap>),
    Memory(HashMap<String, Tensor>),
}

pub struct WeightStore {
    backing: StoreBacking,
    /// Maps tensor name -> index into `StoreBacking::Mmap`.
    index: HashMap<String, usize>,
    dtype: DType,
    device: Device,
    load_pinned: bool,
}

impl WeightStore {
    pub fn from_mmap_files<P: AsRef<Path>>(
        paths: &[P],
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        let mut mmaps = Vec::with_capacity(paths.len());
        let mut index = HashMap::default();
        for (i, path) in paths.iter().enumerate() {
            let file = File::open(path.as_ref()).map_err(|e| {
                Error::InvalidArg(format!(
                    "failed to open safetensors {}: {e}",
                    path.as_ref().display()
                ))
            })?;
            // SAFETY: File is read-only mapped for weight loading; callers ensure the file is not truncated externally.
            let mmap = unsafe { Mmap::map(&file) }.map_err(|e| {
                Error::InvalidArg(format!(
                    "failed to mmap safetensors {}: {e}",
                    path.as_ref().display()
                ))
            })?;
            let st = SafeTensors::deserialize(&mmap).map_err(|e| {
                Error::InvalidArg(format!(
                    "failed to parse safetensors {}: {e}",
                    path.as_ref().display()
                ))
            })?;
            for name in st.names() {
                index.insert(name.to_string(), i);
            }
            mmaps.push(mmap);
        }
        Ok(Self {
            backing: StoreBacking::Mmap(mmaps),
            index,
            dtype,
            device: device.clone(),
            load_pinned: false,
        })
    }

    pub fn from_safetensors_file<P: AsRef<Path>>(
        path: P,
        dtype: DType,
        device: &Device,
    ) -> Result<Self> {
        Self::from_mmap_files(&[path], dtype, device)
    }

    pub fn from_tensors(tensors: HashMap<String, Tensor>, dtype: DType, device: &Device) -> Self {
        Self {
            backing: StoreBacking::Memory(tensors),
            index: HashMap::default(),
            dtype,
            device: device.clone(),
            load_pinned: false,
        }
    }

    pub fn with_pinned_host(mut self, enabled: bool) -> Self {
        self.load_pinned = enabled;
        self
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        match &self.backing {
            StoreBacking::Mmap(_) => self.index.contains_key(name),
            StoreBacking::Memory(map) => map.contains_key(name),
        }
    }

    pub fn names(&self) -> Vec<String> {
        match &self.backing {
            StoreBacking::Mmap(_) => self.index.keys().cloned().collect(),
            StoreBacking::Memory(map) => map.keys().cloned().collect(),
        }
    }

    pub fn load_tensor_native_dtype(&self, name: &str) -> Result<Tensor> {
        let raw = match &self.backing {
            StoreBacking::Mmap(mmaps) => {
                let &shard = self
                    .index
                    .get(name)
                    .ok_or_else(|| Error::InvalidArg(format!("missing tensor '{name}'")))?;
                let st = SafeTensors::deserialize(&mmaps[shard])
                    .map_err(|e| Error::InvalidArg(format!("safetensors error: {e}")))?;
                let view = st
                    .tensor(name)
                    .map_err(|e| Error::InvalidArg(format!("missing tensor '{name}': {e}")))?;
                let file_dt = from_safetensors_dtype(view.dtype())?;
                let shape = Shape::from_dims(view.shape());
                Tensor::from_bytes(view.data().to_vec(), shape, file_dt, &Device::Cpu)?
            }
            StoreBacking::Memory(map) => map
                .get(name)
                .ok_or_else(|| Error::InvalidArg(format!("missing tensor '{name}'")))?
                .clone(),
        };
        if self.device.is_cpu() && self.load_pinned {
            return raw.to_pinned();
        }
        raw.to_device(&self.device)
    }

    pub fn load_tensor(
        &self,
        name: &str,
        expected_shape: Option<&Shape>,
        target_dtype: Option<DType>,
    ) -> Result<Tensor> {
        let want_dt = target_dtype.unwrap_or(self.dtype);
        let raw = match &self.backing {
            StoreBacking::Mmap(mmaps) => {
                let &shard = self
                    .index
                    .get(name)
                    .ok_or_else(|| Error::InvalidArg(format!("missing tensor '{name}'")))?;
                let st = SafeTensors::deserialize(&mmaps[shard])
                    .map_err(|e| Error::InvalidArg(format!("safetensors error: {e}")))?;
                let view = st
                    .tensor(name)
                    .map_err(|e| Error::InvalidArg(format!("missing tensor '{name}': {e}")))?;
                let file_dt = from_safetensors_dtype(view.dtype())?;
                let shape = Shape::from_dims(view.shape());
                let t = Tensor::from_bytes(view.data().to_vec(), shape, file_dt, &Device::Cpu)?;
                t.to_dtype(want_dt)?
            }
            StoreBacking::Memory(map) => {
                let t = map
                    .get(name)
                    .ok_or_else(|| Error::InvalidArg(format!("missing tensor '{name}'")))?;
                t.to_dtype(want_dt)?
            }
        };

        if let Some(exp) = expected_shape
            && raw.shape() != exp
        {
            return Err(Error::ShapeMismatch(format!(
                "tensor '{name}' expected shape {:?}, got {:?}",
                exp.dims(),
                raw.dims()
            )));
        }

        if self.device.is_cpu() && self.load_pinned {
            return raw.to_pinned();
        }
        raw.to_device(&self.device)
    }

    pub fn var_prefix(self: &Arc<Self>) -> VarPrefix {
        VarPrefix {
            store: Arc::clone(self),
            prefix: String::new(),
            dtype: self.dtype,
            device: self.device.clone(),
        }
    }
}

#[derive(Clone)]
pub struct VarPrefix {
    store: Arc<WeightStore>,
    prefix: String,
    dtype: DType,
    device: Device,
}

impl VarPrefix {
    pub fn pp<S: AsRef<str>>(&self, part: S) -> Self {
        let p = part.as_ref();
        let prefix = if self.prefix.is_empty() {
            p.to_string()
        } else if p.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{p}", self.prefix)
        };
        Self {
            store: Arc::clone(&self.store),
            prefix,
            dtype: self.dtype,
            device: self.device.clone(),
        }
    }

    fn full_name(&self, name: &str) -> String {
        if self.prefix.is_empty() {
            name.to_string()
        } else if name.is_empty() {
            self.prefix.clone()
        } else {
            format!("{}.{name}", self.prefix)
        }
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    pub fn contains_tensor(&self, name: &str) -> bool {
        self.store.contains_tensor(&self.full_name(name))
    }

    pub fn get<S: Into<Shape>>(&self, shape: S, name: &str) -> Result<Tensor> {
        let full = self.full_name(name);
        let shape = shape.into();
        self.store
            .load_tensor(&full, Some(&shape), Some(self.dtype))
    }

    pub fn get_opt<S: Into<Shape>>(&self, shape: S, name: &str) -> Result<Option<Tensor>> {
        let full = self.full_name(name);
        if !self.store.contains_tensor(&full) {
            return Ok(None);
        }
        let shape = shape.into();
        self.store
            .load_tensor(&full, Some(&shape), Some(self.dtype))
            .map(Some)
    }

    pub fn get_as<S: Into<Shape>>(&self, shape: S, name: &str, dtype: DType) -> Result<Tensor> {
        let full = self.full_name(name);
        let shape = shape.into();
        self.store.load_tensor(&full, Some(&shape), Some(dtype))
    }

    pub fn get_raw(&self, name: &str) -> Result<Tensor> {
        let full = self.full_name(name);
        self.store.load_tensor(&full, None, None)
    }

    /// Load a tensor preserving its original stored dtype (essential for integer index buffers).
    pub fn get_native_dtype(&self, name: &str) -> Result<Tensor> {
        let full = self.full_name(name);
        self.store.load_tensor_native_dtype(&full)
    }
}
