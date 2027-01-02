use half::{bf16, f16};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    U8,
    I8,
    I32,
    I64,
    U32,
    FP8E4M3,
    FP4E2M1,
}

impl DType {
    pub const fn bits(self) -> usize {
        match self {
            DType::F32 | DType::I32 | DType::U32 => 32,
            DType::I64 => 64,
            DType::F16 | DType::BF16 => 16,
            DType::U8 | DType::I8 | DType::FP8E4M3 => 8,
            DType::FP4E2M1 => 4,
        }
    }

    pub const fn size_in_bytes(self) -> Option<usize> {
        match self {
            DType::FP4E2M1 => None,
            _ => Some(self.bits() / 8),
        }
    }

    pub const fn byte_len(self, elem_count: usize) -> usize {
        (elem_count * self.bits()).div_ceil(8)
    }

    pub const fn is_float(self) -> bool {
        matches!(
            self,
            DType::F32 | DType::F16 | DType::BF16 | DType::FP8E4M3 | DType::FP4E2M1
        )
    }

    pub const fn is_quantized(self) -> bool {
        matches!(self, DType::FP8E4M3 | DType::FP4E2M1)
    }

    pub const fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::U8 => "u8",
            DType::I8 => "i8",
            DType::I32 => "i32",
            DType::I64 => "i64",
            DType::U32 => "u32",
            DType::FP8E4M3 => "fp8_e4m3",
            DType::FP4E2M1 => "fp4_e2m1",
        }
    }
}

mod private {
    pub trait Sealed {}
}

pub trait PodElement: private::Sealed + Copy + Send + Sync + 'static {
    const DTYPE: DType;
}

macro_rules! impl_pod_element {
    ($($ty:ty => $dt:expr),* $(,)?) => {
        $(
            impl private::Sealed for $ty {}
            impl PodElement for $ty {
                const DTYPE: DType = $dt;
            }
        )*
    };
}

impl_pod_element! {
    f32 => DType::F32,
    f16 => DType::F16,
    bf16 => DType::BF16,
    u8 => DType::U8,
    i8 => DType::I8,
    i32 => DType::I32,
    i64 => DType::I64,
    u32 => DType::U32,
}
