#[cfg(feature = "cuda")]
use std::sync::Arc;

#[cfg(feature = "cuda")]
use crate::cuda_rt::CudaContext;
use crate::error::Result;

#[derive(Clone)]
pub enum Device {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(Arc<CudaContext>),
}

impl std::fmt::Debug for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Device::Cpu => write!(f, "Device::Cpu"),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => write!(f, "Device::Cuda({})", ctx.ordinal()),
        }
    }
}

impl Device {
    #[cfg(feature = "cuda")]
    pub fn new_cuda(ordinal: usize) -> Result<Self> {
        Ok(Self::Cuda(CudaContext::new(ordinal)?))
    }

    #[cfg(feature = "cuda")]
    pub fn from_cuda_context(ctx: Arc<CudaContext>) -> Self {
        Self::Cuda(ctx)
    }

    pub fn is_cpu(&self) -> bool {
        matches!(self, Device::Cpu)
    }

    pub fn is_cuda(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            matches!(self, Device::Cuda(_))
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn same_device(&self, other: &Device) -> bool {
        match (self, other) {
            (Device::Cpu, Device::Cpu) => true,
            #[cfg(feature = "cuda")]
            (Device::Cuda(a), Device::Cuda(b)) => a.ordinal() == b.ordinal(),
            #[cfg(feature = "cuda")]
            _ => false,
        }
    }

    #[cfg(feature = "cuda")]
    pub fn cuda_context(&self) -> Option<&Arc<CudaContext>> {
        match self {
            Device::Cuda(ctx) => Some(ctx),
            Device::Cpu => None,
        }
    }

    pub fn synchronize(&self) -> Result<()> {
        match self {
            Device::Cpu => Ok(()),
            #[cfg(feature = "cuda")]
            Device::Cuda(ctx) => {
                ctx.sync_copy()?;
                ctx.sync_compute()
            }
        }
    }
}
