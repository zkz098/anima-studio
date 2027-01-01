use candle_core::{Result, bail};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum FaLayout {
    Bshd,
    Bhsd,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum FaArch {
    Sm80,
    Sm89,
    Sm120,
}

impl FaArch {
    pub(super) fn from_cc(cc: (i32, i32)) -> Option<Self> {
        match cc {
            (12, 0) => Some(Self::Sm120),
            (8, 9) => Some(Self::Sm89),
            (8, 0) | (8, 6) => Some(Self::Sm80),
            _ => None,
        }
    }
}

macro_rules! arch_cubins {
    ($prefix:literal, $dir:literal) => {
        [
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d64_c0_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d64_c0_e1.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d64_c1_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d64_c1_e1.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d128_c0_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d128_c0_e1.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d128_c1_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bshd_d128_c1_e1.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d64_c0_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d64_c0_e1.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d64_c1_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d64_c1_e1.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d128_c0_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d128_c0_e1.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d128_c1_e0.cubin"
            )),
            include_bytes!(concat!(
                "../../cubins/",
                $prefix,
                $dir,
                "/bhsd_d128_c1_e1.cubin"
            )),
        ]
    };
}

#[cfg(target_os = "windows")]
const SM80: [&[u8]; 16] = arch_cubins!("win_x64/", "sm_80");
#[cfg(target_os = "windows")]
const SM89: [&[u8]; 16] = arch_cubins!("win_x64/", "sm_89");
#[cfg(target_os = "windows")]
const SM120: [&[u8]; 16] = arch_cubins!("win_x64/", "sm_120");

#[cfg(not(target_os = "windows"))]
const SM80: [&[u8]; 16] = arch_cubins!("", "sm_80");
#[cfg(not(target_os = "windows"))]
const SM89: [&[u8]; 16] = arch_cubins!("", "sm_89");
#[cfg(not(target_os = "windows"))]
const SM120: [&[u8]; 16] = arch_cubins!("", "sm_120");

pub(super) fn lookup_cubin(
    arch: FaArch,
    layout: FaLayout,
    d: usize,
    is_causal: bool,
    even_k: bool,
) -> Result<(&'static [u8], &'static str)> {
    let d_idx = match d {
        64 => 0usize,
        128 => 4usize,
        _ => bail!("cutile_fa_aot unsupported head dim: D={d}"),
    };
    let l_idx = match layout {
        FaLayout::Bshd => 0usize,
        FaLayout::Bhsd => 8usize,
    };
    let idx = l_idx + d_idx + (usize::from(is_causal) << 1) + usize::from(even_k);
    let table = match arch {
        FaArch::Sm80 => &SM80,
        FaArch::Sm89 => &SM89,
        FaArch::Sm120 => &SM120,
    };
    let entry = match layout {
        FaLayout::Bshd => "fmha_bshd_bf16_entry",
        FaLayout::Bhsd => "fmha_bhsd_bf16_entry",
    };
    Ok((table[idx], entry))
}
