// Build script for compiling HIP C++ kernels (`hip/*.hip`) into a static library
// when the `hip` feature is enabled (it is on by default; swik is Radeon-only).
//
// `cargo build --release --no-default-features` skips this completely.

fn main() {
    #[cfg(feature = "hip")]
    build_hip();
}

#[cfg(feature = "hip")]
fn build_hip() {
    let sources = [
        "hip/runtime.hip",
        "hip/matmul.hip",
        "hip/quant_matmul.hip",
        "hip/quant_wmma16.hip",
        "hip/rms_norm.hip",
        "hip/rope.hip",
        "hip/shortconv.hip",
        "hip/attention.hip",
        "hip/elementwise.hip",
    ];
    println!("cargo:rerun-if-changed=hip/kernels.h");
    println!("cargo:rerun-if-changed=hip/quant_tables.h");
    println!("cargo:rerun-if-env-changed=HIP_ARCHS");
    println!("cargo:rerun-if-env-changed=HIP_ARCH");
    println!("cargo:rerun-if-env-changed=HIPCC");
    for src in &sources {
        println!("cargo:rerun-if-changed={src}");
    }

    build_hip_target(&sources);
}

#[cfg(all(feature = "hip", target_os = "linux"))]
fn build_hip_target(sources: &[&str]) {
    use std::env;
    use std::path::PathBuf;
    use std::process::Command;

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
    // Build a fat binary for all RDNA4 targets (gfx1200 + gfx1201) by default.
    // Override with e.g. `HIP_ARCHS=gfx1200` or `HIP_ARCHS=gfx1200,gfx1201`.
    let hip_archs_raw = env::var("HIP_ARCHS")
        .or_else(|_| env::var("HIP_ARCH"))
        .unwrap_or_else(|_| "gfx1200,gfx1201".to_string());
    let arch_flags: Vec<String> = hip_archs_raw
        .split(|c| c == ',' || c == ';' || c == ' ')
        .filter(|s| !s.is_empty())
        .map(|a| format!("--offload-arch={a}"))
        .collect();
    assert!(!arch_flags.is_empty(), "HIP_ARCHS must specify at least one target");
    let hipcc = env::var("HIPCC").unwrap_or_else(|_| "hipcc".to_string());

    let mut objects = Vec::with_capacity(sources.len());
    for src in sources {
        let stem = std::path::Path::new(src)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap();
        let obj = out_dir.join(format!("{stem}.o"));

        let mut cmd = Command::new(&hipcc);
        cmd.args(["-x", "hip", "-O3", "-fPIC", "-std=c++17"]);
        cmd.args(&arch_flags);
        cmd.args(["-Ihip", "-c", src, "-o"]).arg(&obj);
        let status = cmd.status().unwrap_or_else(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                panic!(
                    "`{hipcc}` was not found. swik needs ROCm's HIP compiler to build. \
                     Install ROCm and make sure `hipcc` is on PATH (or set HIPCC=/path/to/hipcc): \
                     https://rocm.docs.amd.com/projects/install-on-linux/en/latest/"
                );
            }
            panic!("failed to invoke {hipcc}: {e}");
        });

        if !status.success() {
            panic!("{hipcc} failed compiling {src} for {hip_archs_raw}");
        }
        objects.push(obj);
    }

    let lib_path = out_dir.join("libswik_hip.a");
    let mut ar_cmd = Command::new("ar");
    ar_cmd.arg("rcs").arg(&lib_path);
    for obj in &objects {
        ar_cmd.arg(obj);
    }
    let status = ar_cmd
        .status()
        .expect("failed to invoke `ar` to archive HIP objects");
    if !status.success() {
        panic!("`ar rcs` failed for {}", lib_path.display());
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=swik_hip");
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=stdc++");
}

#[cfg(all(feature = "hip", not(target_os = "linux")))]
fn build_hip_target(_sources: &[&str]) {
    panic!("HIP build is currently implemented for Linux only (see `build_hip_target` in build.rs)");
}
