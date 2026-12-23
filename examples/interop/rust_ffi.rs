//! Minimal Rust FFI binding to Zero's generated `add_rms.c` (`zero_add_rms_cpu`).
//!
//! Compile `build/add_rms/add_rms.c` into `libzero_add_rms.a` (or `.so`/`.dll`) and link it
//! via `build.rs` (`println!("cargo:rustc-link-lib=zero_add_rms");`).

#[repr(C, align(16))]
struct AlignedRow([f32; 1024]);

extern "C" {
    fn zero_add_rms_cpu(
        n: u64,
        d: u64,
        eps: f32,
        x: *const f32,
        skip: *const f32,
        w: *const f32,
        y: *mut f32,
    ) -> i32;
}

fn main() {
    let x = vec![AlignedRow([1.5; 1024]); 2];
    let skip = vec![AlignedRow([0.5; 1024]); 2];
    let w = AlignedRow([1.0; 1024]);
    let mut y = vec![AlignedRow([0.0; 1024]); 2];

    let rc = unsafe {
        zero_add_rms_cpu(
            2,
            1024,
            1e-5,
            x.as_ptr() as *const f32,
            skip.as_ptr() as *const f32,
            w.0.as_ptr(),
            y.as_mut_ptr() as *mut f32,
        )
    };
    assert_eq!(rc, 0, "zero_add_rms_cpu failed with rc={rc}");
    println!("Rust FFI -> zero_add_rms_cpu OK (y[0][0]={:.6})", y[0].0[0]);
}
