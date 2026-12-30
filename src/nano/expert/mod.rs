//! CPU MoE expert compute.
//!
//! This module is independent of HIP so the kernels and the thread pool can
//! be built and tested on CPU-only machines.  The bitwise reference is
//! `crate::nano::quant::dot_row_q8k`; every SIMD path must reproduce its
//! per-block integer sum and f32 accumulation order exactly.

pub mod activation;
pub mod avx512;
pub mod copy;
pub mod forward;
pub mod kernels;
#[cfg(feature = "hip")]
pub mod overlap;
pub mod pcie;
pub mod pool;
pub mod verify;

pub use activation::relu_sqr;
pub use forward::expert_forward;

/// Which CPU instruction set an expert kernel uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CpuKernel {
    /// The readable scalar reference (`quant::dot_row_q8k`).
    Scalar,
    /// AVX2 integer decode + dot.
    Avx2,
    /// AVX-512 VNNI integer decode + dot.
    Avx512,
}

impl CpuKernel {
    pub fn name(self) -> &'static str {
        match self {
            CpuKernel::Scalar => "scalar",
            CpuKernel::Avx2 => "avx2",
            CpuKernel::Avx512 => "avx512",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "scalar" => Some(CpuKernel::Scalar),
            "avx2" => Some(CpuKernel::Avx2),
            "avx512" => Some(CpuKernel::Avx512),
            _ => None,
        }
    }

    /// Whether this instruction set can run on the current CPU.
    pub fn available(self) -> bool {
        match self {
            CpuKernel::Scalar => true,
            CpuKernel::Avx2 => cfg!(target_arch = "x86_64") && std::is_x86_feature_detected!("avx2"),
            CpuKernel::Avx512 => {
                cfg!(target_arch = "x86_64")
                    && std::is_x86_feature_detected!("avx2")
                    && std::is_x86_feature_detected!("avx512f")
                    && std::is_x86_feature_detected!("avx512bw")
                    && std::is_x86_feature_detected!("avx512vnni")
            }
        }
    }

    /// Default fallback when there is no stored PC measurement.
    pub fn fastest_available() -> Self {
        if CpuKernel::Avx512.available() {
            CpuKernel::Avx512
        } else if CpuKernel::Avx2.available() {
            CpuKernel::Avx2
        } else {
            CpuKernel::Scalar
        }
    }
}
