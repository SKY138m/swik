//! `swik probe` command-line interface.

use std::path::PathBuf;

use super::cache::default_cache_path;
use super::report::{format_json, format_report};
use super::startup::Overrides;
use super::{RunOptions, cpu};

fn usage() -> &'static str {
    "swik probe: measure this PC and choose starting values for Mistral 5 Nano\n\
     \n\
     Usage:\n\
       swik probe [options]\n\
     \n\
     Options:\n\
       -m, --model <path>         Model GGUF (used for SSD probe and fingerprint)\n\
       --device <id>              HIP GPU device index (default: 0)\n\
       --cache <path>             Probe JSON cache path\n\
                                  (default: $SWIK_PROBE_CACHE, else the platform cache dir:\n\
                                   Linux $XDG_CACHE_HOME or ~/.cache, Windows %LOCALAPPDATA%)\n\
       --force, --remeasure       Ignore the cache and measure everything again\n\
       --no-latency               Skip the GPU<->CPU flag round-trip probe\n\
       --json                     Print the complete outcome as JSON\n\
       --pcie-share <pct>         Override the PCIe share (0..100)\n\
       --ram-experts <GiB>        Override the RAM expert budget in GiB\n\
       --cpu-threads <n>          Override the CPU worker thread count\n\
       --cpu-kernel <name>        Override the CPU kernel (avx2, avx512, scalar)\n\
       -h, --help                 Show this help\n\
     \n\
     The first run measures (target: 10 s). Later runs load the cache, do the\n\
     0.3 s RAM check and only re-measure groups whose fingerprint changed or\n\
     that were marked temporary (target: 1 s)."
}

fn parse_number<T: std::str::FromStr>(arg: &str, name: &str) -> Result<T, String> {
    arg.parse::<T>()
        .map_err(|_| format!("invalid value for {name}: {arg}"))
}

pub fn run(args: &[String]) -> i32 {
    match run_inner(args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    }
}

fn run_inner(args: &[String]) -> Result<(), String> {
    let mut model = std::env::var_os("SWIK_MODEL").map(PathBuf::from);
    let mut device = 0i32;
    let mut cache_path = default_cache_path();
    let mut force = false;
    let mut include_latency = true;
    let mut json = false;
    let mut overrides = Overrides::default();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut next = |name: &str| -> Result<String, String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}"))
        };
        match arg {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(());
            }
            "-m" | "--model" => model = Some(PathBuf::from(next(arg)?)),
            "--device" => device = parse_number(&next(arg)?, "--device")?,
            "--cache" => cache_path = PathBuf::from(next(arg)?),
            "--force" | "--remeasure" => force = true,
            "--no-latency" => include_latency = false,
            "--json" => json = true,
            "--pcie-share" => {
                let v: f64 = parse_number(&next(arg)?, "--pcie-share")?;
                if !(0.0..=100.0).contains(&v) {
                    return Err("--pcie-share must be between 0 and 100".to_string());
                }
                overrides.pcie_share_pct = Some(v);
            }
            "--ram-experts" => {
                let v: f64 = parse_number(&next(arg)?, "--ram-experts")?;
                if v < 0.0 {
                    return Err("--ram-experts must be >= 0".to_string());
                }
                overrides.ram_experts_gib = Some(v);
            }
            "--cpu-threads" => {
                let v: usize = parse_number(&next(arg)?, "--cpu-threads")?;
                if v == 0 {
                    return Err("--cpu-threads must be >= 1".to_string());
                }
                overrides.cpu_threads = Some(v);
            }
            "--cpu-kernel" => {
                let v = next(arg)?;
                let avail: Vec<String> = cpu::available_kernels()
                    .iter()
                    .map(|k| k.name().to_string())
                    .collect();
                if !avail.iter().any(|k| k == &v) {
                    return Err(format!(
                        "--cpu-kernel {v} is not available on this CPU (available: {})",
                        avail.join(", ")
                    ));
                }
                overrides.cpu_kernel = Some(v);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let opts = RunOptions {
        model,
        device,
        cache_path,
        force,
        include_latency,
        overrides,
        print_progress: !json,
    };
    let outcome = super::run(&opts)?;
    if json {
        println!("{}", format_json(&outcome)?);
    } else {
        println!("{}", format_report(&outcome));
    }
    Ok(())
}
