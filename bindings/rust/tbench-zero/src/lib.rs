//! Safe zero-copy Rust bindings to Z3-verified Tbench Zero C11 kernels.
//!
//! Link target: `libtbench_zero_kernels.a` built automatically by `build.rs`
//! from verified `zero build --target cpu:c11` outputs.

use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ops::{Deref, DerefMut};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroStatus {
    Ok = 0,
    NullPointer = 1,
    MisalignedPointer = 2,
    NonFiniteScalar = 3,
    ContractViolation = 4,
    DeviceLaunchError = 5,
    AliasingOverlap = 6,
    ShapeMismatch = 7,
}

impl ZeroStatus {
    pub fn from_rc(rc: i32) -> Result<(), Self> {
        match rc {
            0 => Ok(()),
            1 => Err(Self::NullPointer),
            2 => Err(Self::MisalignedPointer),
            3 => Err(Self::NonFiniteScalar),
            4 => Err(Self::ContractViolation),
            5 => Err(Self::DeviceLaunchError),
            6 => Err(Self::AliasingOverlap),
            _ => Err(Self::ContractViolation),
        }
    }
}

/// 16-byte aligned contiguous buffer guaranteeing SIMD / vec4 / Tensor Core pointer alignment.
pub struct AlignedBuffer<T: Copy> {
    ptr: *mut T,
    len: usize,
    layout: Layout,
}

impl<T: Copy> AlignedBuffer<T> {
    pub fn zeroed(len: usize) -> Self {
        let cap = len.max(1);
        let bytes = cap * std::mem::size_of::<T>();
        let align = 16.max(std::mem::align_of::<T>());
        let layout = Layout::from_size_align(bytes, align).expect("invalid aligned layout");
        let ptr = unsafe { alloc_zeroed(layout) as *mut T };
        assert!(!ptr.is_null(), "allocation failed");
        Self { ptr, len, layout }
    }

    pub fn from_slice(src: &[T]) -> Self {
        let mut buf = Self::zeroed(src.len());
        buf.copy_from_slice(src);
        buf
    }
}

impl<T: Copy> Deref for AlignedBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl<T: Copy> DerefMut for AlignedBuffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

impl<T: Copy> Drop for AlignedBuffer<T> {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr as *mut u8, self.layout) };
    }
}

/// IEEE-754 f32 -> BF16 round-to-nearest-even encoder matching Zero's verified C11/CUDA helpers.
pub fn f32_to_bf16(f: f32) -> u16 {
    let u = f.to_bits();
    if (u & 0x7fff_ffff) > 0x7f80_0000 {
        return ((u >> 16) | 0x0040) as u16;
    }
    let bias = 0x7fff_u32 + ((u >> 16) & 1);
    ((u.wrapping_add(bias)) >> 16) as u16
}

/// BF16 -> IEEE-754 f32 decoder.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

extern "C" {
    pub fn zero_swiglu_cpu(n: u64, gate: *const f32, up: *const f32, out: *mut f32) -> i32;
    pub fn zero_add_rms_cpu(
        n: u64,
        d: u64,
        eps: f32,
        x: *const f32,
        skip: *const f32,
        w: *const f32,
        y: *mut f32,
    ) -> i32;
    pub fn zero_softmax_cpu(n: u64, d: u64, x: *const f32, y: *mut f32) -> i32;
    pub fn zero_gemm_wmma_cpu(
        m: u64,
        n: u64,
        k: u64,
        a: *const u16,
        b: *const u16,
        c: *mut f32,
    ) -> i32;
}

pub fn swiglu(gate: &[f32], up: &[f32], out: &mut [f32]) -> Result<(), ZeroStatus> {
    if gate.len() != up.len() || gate.len() != out.len() {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe { zero_swiglu_cpu(gate.len() as u64, gate.as_ptr(), up.as_ptr(), out.as_mut_ptr()) };
    ZeroStatus::from_rc(rc)
}

pub fn add_rms(
    rows: u64,
    cols: u64,
    eps: f32,
    x: &[f32],
    skip: &[f32],
    w: &[f32],
    y: &mut [f32],
) -> Result<(), ZeroStatus> {
    let total = (rows as usize) * (cols as usize);
    if x.len() != total || skip.len() != total || y.len() != total || w.len() != cols as usize {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe {
        zero_add_rms_cpu(
            rows,
            cols,
            eps,
            x.as_ptr(),
            skip.as_ptr(),
            w.as_ptr(),
            y.as_mut_ptr(),
        )
    };
    ZeroStatus::from_rc(rc)
}

pub fn softmax(rows: u64, cols: u64, x: &[f32], y: &mut [f32]) -> Result<(), ZeroStatus> {
    let total = (rows as usize) * (cols as usize);
    if x.len() != total || y.len() != total {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe { zero_softmax_cpu(rows, cols, x.as_ptr(), y.as_mut_ptr()) };
    ZeroStatus::from_rc(rc)
}

pub fn gemm_wmma_bf16(
    m: u64,
    n: u64,
    k: u64,
    a_bf16: &[u16],
    b_bf16: &[u16],
    c: &mut [f32],
) -> Result<(), ZeroStatus> {
    if a_bf16.len() != (m * k) as usize
        || b_bf16.len() != (k * n) as usize
        || c.len() != (m * n) as usize
    {
        return Err(ZeroStatus::ShapeMismatch);
    }
    let rc = unsafe { zero_gemm_wmma_cpu(m, n, k, a_bf16.as_ptr(), b_bf16.as_ptr(), c.as_mut_ptr()) };
    ZeroStatus::from_rc(rc)
}
