use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let build_dir = env::var("TBENCH_ZERO_BUILD_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|_| manifest_dir.join("../../../dist_build"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cc = env::var("CC").unwrap_or_else(|_| "cc".to_string());

    let kernels = ["swiglu", "add_rms", "softmax", "gemm_wmma"];
    let mut objs: Vec<PathBuf> = Vec::new();

    for k in &kernels {
        let c_path = build_dir.join(format!("{k}.c"));
        println!("cargo:rerun-if-changed={}", c_path.display());
        let obj_path = out_dir.join(format!("{k}.o"));
        let status = Command::new(&cc)
            .args([
                "-std=c11",
                "-O2",
                "-ffp-contract=off",
                "-I",
                build_dir.to_str().unwrap(),
                "-c",
                c_path.to_str().unwrap(),
                "-o",
                obj_path.to_str().unwrap(),
            ])
            .status()
            .expect("failed to invoke C compiler for Tbench Zero kernel");
        assert!(status.success(), "C compiler failed on {}", c_path.display());
        objs.push(obj_path);
    }

    let archive = out_dir.join("libtbench_zero_kernels.a");
    let mut ar = Command::new("ar");
    ar.arg("rcs").arg(&archive);
    for obj in &objs {
        ar.arg(obj);
    }
    let ar_status = ar.status().expect("failed to invoke ar");
    assert!(ar_status.success(), "ar failed creating static archive");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tbench_zero_kernels");
    if cfg!(not(target_os = "windows")) {
        println!("cargo:rustc-link-lib=m");
    }
}
