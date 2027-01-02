// Build script for compiling HIP C++ kernels (`hip/*.hip`) into a static library
// when the `hip` feature is enabled (it is on by default; swik is Radeon-only).
//
// Linux uses ROCm's hipcc/ar and links amdhip64 + stdc++.
// Windows uses the HIP SDK's hipcc (or hipcc.bat via cmd /C), llvm-ar/lib.exe,
// and links amdhip64.lib. `cargo build --release --no-default-features` skips
// this completely.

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
        "hip/quant_gemv.hip",
        "hip/quant_gemv_act.hip",
        "hip/nano.hip",
        "hip/nano_step.hip",
        "hip/nano_ffn.hip",
        "hip/nano_expert.hip",
        "hip/nano_expert_batch.hip",
        "hip/nano_expert_plan.hip",
        "hip/nano_router.hip",
        "hip/nano_gdp_core.hip",
        "hip/nano_gdp.hip",
        "hip/nano_sparse.hip",
        "hip/nano_moe.hip",
        "hip/nano_prompt.hip",
        "hip/nano_mtp.hip",
        "hip/quant_wmma16.hip",
        "hip/glimmer_decode.hip",
        "hip/glimmer_verify.hip",
        "hip/rms_norm.hip",
        "hip/rope.hip",
        "hip/shortconv.hip",
        "hip/attention.hip",
        "hip/elementwise.hip",
        "hip/probe.hip",
    ];
    println!("cargo:rerun-if-changed=hip/kernels.h");
    println!("cargo:rerun-if-changed=hip/quant_tables.h");
    println!("cargo:rerun-if-changed=hip/quant_sb32.h");
    println!("cargo:rerun-if-changed=hip/nano_wave.h");
    println!("cargo:rerun-if-changed=hip/wmma_common.h");
    println!("cargo:rerun-if-changed=hip/nano_act.h");
    println!("cargo:rerun-if-changed=hip/nano_expert.h");
    println!("cargo:rerun-if-changed=hip/nano_expert_plan.h");
    println!("cargo:rerun-if-changed=hip/quant_gemv.h");
    println!("cargo:rerun-if-changed=hip/launch.h");
    println!("cargo:rerun-if-changed=hip/glimmer_rows.h");
    println!("cargo:rerun-if-changed=hip/glimmer_gemm_rows.h");
    println!("cargo:rerun-if-changed=hip/prefetch.h");
    println!("cargo:rerun-if-changed=hip/kv_store.h");
    println!("cargo:rerun-if-env-changed=HIP_ARCHS");
    println!("cargo:rerun-if-env-changed=HIP_ARCH");
    println!("cargo:rerun-if-env-changed=HIPCC");
    println!("cargo:rerun-if-env-changed=HIP_PATH");
    println!("cargo:rerun-if-env-changed=ROCM_PATH");
    println!("cargo:rerun-if-env-changed=AR");
    println!("cargo:rerun-if-env-changed=LIB");
    for src in &sources {
        println!("cargo:rerun-if-changed={src}");
    }

    build_hip_target(&sources);
}

#[cfg(feature = "hip")]
fn build_hip_target(sources: &[&str]) {
    use std::env;
    use std::path::{Path, PathBuf};

    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let windows = target_os == "windows";
    if !windows && target_os != "linux" {
        panic!(
            "HIP build is implemented for Linux and Windows only (target OS: {target_os})"
        );
    }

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
    assert!(
        !arch_flags.is_empty(),
        "HIP_ARCHS must specify at least one target"
    );
    let hipcc = resolve_hipcc(windows);

    let mut objects = Vec::with_capacity(sources.len());
    for src in sources {
        let stem = Path::new(src)
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap();
        let obj = out_dir.join(format!(
            "{stem}.{}",
            if windows { "obj" } else { "o" }
        ));

        let mut cmd = hipcc_command(&hipcc, windows);
        cmd.args(["-x", "hip", "-O3", "-std=c++17"]);
        if !windows {
            cmd.arg("-fPIC");
        }
        cmd.args(&arch_flags);
        cmd.args(["-Ihip", "-c", src, "-o"]).arg(&obj);
        let status = cmd.status().unwrap_or_else(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                panic!(
                    "`{}` was not found. swik needs the AMD HIP SDK to build. \
                     Install the HIP SDK for Windows (or ROCm on Linux), add its bin \
                     directory to PATH, and set HIP_PATH/HIPCC if needed: \
                     https://rocm.docs.amd.com/projects/install-on-windows/",
                    hipcc.display()
                );
            }
            panic!("failed to invoke {}: {e}", hipcc.display());
        });

        if !status.success() {
            panic!(
                "{} failed compiling {src} for {hip_archs_raw}",
                hipcc.display()
            );
        }
        objects.push(obj);
    }

    let lib_path = out_dir.join(if windows {
        "swik_hip.lib"
    } else {
        "libswik_hip.a"
    });
    archive_objects(&lib_path, &objects, windows);

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=swik_hip");
    if windows {
        if let Some(hip_path) = find_hip_path(windows) {
            println!(
                "cargo:rustc-link-search=native={}",
                hip_path.join("lib").display()
            );
        } else {
            println!(
                "cargo:warning=HIP_PATH was not found; the linker may not find amdhip64.lib"
            );
        }
        println!("cargo:rustc-link-lib=dylib=amdhip64");
    } else {
        // ROCm packages install outside the linker's default search path.
        let rocm = find_hip_path(windows).unwrap_or_else(|| PathBuf::from("/opt/rocm"));
        let rocm_lib = rocm.join("lib");
        if rocm_lib.join("libamdhip64.so").is_file() {
            println!("cargo:rustc-link-search=native={}", rocm_lib.display());
        }
        println!("cargo:rustc-link-lib=dylib=amdhip64");
        println!("cargo:rustc-link-lib=dylib=stdc++");
    }
}

#[cfg(feature = "hip")]
fn resolve_hipcc(windows: bool) -> std::path::PathBuf {
    use std::env;
    use std::path::PathBuf;

    if let Some(path) = env::var_os("HIPCC") {
        if !path.is_empty() {
            return PathBuf::from(path);
        }
    }
    if windows {
        if let Some(hip_path) = find_hip_path(windows) {
            for name in ["hipcc.exe", "hipcc.bat", "hipcc"] {
                let candidate = hip_path.join("bin").join(name);
                if candidate.is_file() {
                    return candidate;
                }
            }
        }
    }
    PathBuf::from("hipcc")
}

#[cfg(feature = "hip")]
fn find_hip_path(windows: bool) -> Option<std::path::PathBuf> {
    use std::env;
    use std::path::PathBuf;

    for key in ["HIP_PATH", "ROCM_PATH"] {
        if let Some(value) = env::var_os(key) {
            let path = PathBuf::from(value);
            if path.is_dir() {
                return Some(path);
            }
        }
    }
    if let Some(hipcc) = env::var_os("HIPCC") {
        let path = PathBuf::from(hipcc);
        if let Some(bin) = path.parent() {
            if let Some(root) = bin.parent() {
                if root.join("lib").is_dir() || root.join("bin").is_dir() {
                    return Some(root.to_path_buf());
                }
            }
        }
    }
    if windows {
        if let Some(program_files) = env::var_os("ProgramFiles") {
            let base = PathBuf::from(program_files).join("AMD").join("ROCm");
            if let Ok(entries) = std::fs::read_dir(&base) {
                let mut versions: Vec<PathBuf> = entries
                    .flatten()
                    .map(|entry| entry.path())
                    .filter(|path| path.is_dir())
                    .collect();
                versions.sort();
                versions.reverse();
                for version in versions {
                    if version.join("lib").join("amdhip64.lib").is_file()
                        || version.join("bin").join("hipcc.exe").is_file()
                        || version.join("bin").join("hipcc.bat").is_file()
                    {
                        return Some(version);
                    }
                }
            }
            if base.join("bin").join("hipcc.exe").is_file()
                || base.join("bin").join("hipcc.bat").is_file()
            {
                return Some(base);
            }
        }
    }
    None
}

#[cfg(feature = "hip")]
fn hipcc_command(hipcc: &std::path::Path, windows: bool) -> std::process::Command {
    use std::process::Command;

    if windows {
        let extension = hipcc
            .extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if extension.is_empty() || extension == "bat" || extension == "cmd" {
            let mut cmd = Command::new("cmd");
            // `call` keeps cmd.exe from stripping the quotes around a path
            // such as `C:\Program Files\AMD\ROCm\7.2\bin\hipcc.bat`.
            cmd.arg("/C").arg("call").arg(hipcc);
            return cmd;
        }
    }
    Command::new(hipcc)
}

#[cfg(feature = "hip")]
fn archive_objects(
    lib_path: &std::path::Path,
    objects: &[std::path::PathBuf],
    windows: bool,
) {
    use std::env;
    use std::path::{Path, PathBuf};

    if windows {
        if let Some(ar) = env::var_os("AR") {
            let ar = Path::new(&ar);
            if is_lib_archiver(ar) {
                run_lib(ar, lib_path, objects);
            } else {
                run_ar(ar, lib_path, objects);
            }
            return;
        }
        if let Some(ar) = find_llvm_ar(windows) {
            run_ar(&ar, lib_path, objects);
            return;
        }
        if let Some(lib) = find_on_path("lib.exe") {
            run_lib(&lib, lib_path, objects);
            return;
        }
        panic!(
            "no archiver found for Windows HIP objects. Set AR to llvm-ar.exe or \
             lib.exe, or install the HIP SDK's llvm-ar."
        );
    }

    let ar = env::var_os("AR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("ar"));
    run_ar(&ar, lib_path, objects);
}

#[cfg(feature = "hip")]
fn is_lib_archiver(path: &std::path::Path) -> bool {
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    matches!(name.as_str(), "lib" | "lib.exe" | "llvm-lib" | "llvm-lib.exe")
}

#[cfg(feature = "hip")]
fn run_lib(
    lib: &std::path::Path,
    lib_path: &std::path::Path,
    objects: &[std::path::PathBuf],
) {
    use std::process::Command;

    let mut cmd = Command::new(lib);
    if let Some(parent) = lib_path.parent() {
        cmd.current_dir(parent);
    }
    let lib_name = lib_path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "swik_hip.lib".to_string());
    cmd.arg("/NOLOGO").arg(format!("/OUT:{lib_name}"));
    for obj in objects {
        cmd.arg(obj);
    }
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", lib.display()));
    if !status.success() {
        panic!("{} failed for {}", lib.display(), lib_path.display());
    }
}

#[cfg(feature = "hip")]
fn run_ar(
    ar: &std::path::Path,
    lib_path: &std::path::Path,
    objects: &[std::path::PathBuf],
) {
    use std::process::Command;

    let mut cmd = Command::new(ar);
    cmd.arg("rcs").arg(lib_path);
    for obj in objects {
        cmd.arg(obj);
    }
    let status = cmd
        .status()
        .unwrap_or_else(|e| panic!("failed to invoke {}: {e}", ar.display()));
    if !status.success() {
        panic!("{} failed for {}", ar.display(), lib_path.display());
    }
}

#[cfg(feature = "hip")]
fn find_llvm_ar(windows: bool) -> Option<std::path::PathBuf> {
    if let Some(hip_path) = find_hip_path(windows) {
        for candidate in [
            hip_path.join("lib").join("llvm").join("bin").join("llvm-ar.exe"),
            hip_path.join("bin").join("llvm-ar.exe"),
            hip_path.join("lib").join("llvm").join("bin").join("llvm-ar"),
            hip_path.join("bin").join("llvm-ar"),
        ] {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    find_on_path("llvm-ar.exe").or_else(|| find_on_path("llvm-ar"))
}

#[cfg(feature = "hip")]
fn find_on_path(name: &str) -> Option<std::path::PathBuf> {
    use std::env;

    let path = env::var_os("PATH")?;
    for dir in env::split_paths(&path) {
        let candidate = dir.join(name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}
