//! Human-readable and JSON reports for the probe.

use std::fmt::Write as _;

use super::ProbeOutcome;
use super::cpu::expert_us;
use super::rules::GIB;

fn nano_plan(
    out: &ProbeOutcome,
) -> Option<(crate::nano::NanoLayout, crate::nano::BudgetPlan)> {
    if out.fingerprint.vram_bytes == 0 || out.model.architecture != "nemochonk" {
        return None;
    }
    let path = out.model.path.as_ref()?;
    let layout = crate::nano::NanoLayout::open(std::path::Path::new(path)).ok()?;
    let ram = super::system::ram_info();
    let ram_override = out
        .startup
        .overrides_used
        .iter()
        .any(|s| s.starts_with("--ram-experts"))
        .then_some(out.startup.ram_experts_bytes);
    let req = crate::nano::BudgetRequest {
        vram_total_bytes: out.fingerprint.vram_bytes,
        vram_reserve_mib: crate::nano::budget::DEFAULT_VRAM_RESERVE_MIB,
        ram_total_bytes: ram.total_bytes,
        ram_available_bytes: ram.available_bytes,
        ram_experts_override_bytes: ram_override,
        context_tokens: crate::nano::budget::DEFAULT_CONTEXT_TOKENS,
        kv_format: crate::nano::KvFormat::default(),
    };
    let plan = crate::nano::BudgetPlan::new(crate::nano::BudgetModel::from_layout(&layout), &req).ok()?;
    Some((layout, plan))
}

fn gbs2(v: f64) -> String {
    format!("{v:.1}")
}

fn us(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.0}")
    } else {
        "-".to_string()
    }
}

fn opt_gbs(v: Option<f64>) -> String {
    v.map(gbs2).unwrap_or_else(|| "-".to_string())
}

fn opt_us(v: Option<f64>) -> String {
    v.map(|g| us(expert_us(g))).unwrap_or_else(|| "-".to_string())
}

fn push_errors(out: &mut String, label: &str, items: &[String]) {
    for item in items {
        let _ = writeln!(out, "  {label}: {item}");
    }
}

pub fn format_report(out: &ProbeOutcome) -> String {
    let mut s = String::new();
    let fp = &out.fingerprint;
    let _ = writeln!(s, "swik probe — PC startup measurements");
    let _ = writeln!(
        s,
        "PC: {} ({} cores / {} threads) | GPU: {} ({} CU, {}) | VRAM {:.2} GiB",
        fp.cpu_model,
        fp.cpu_physical_cores,
        fp.cpu_logical_threads,
        if fp.gpu_model == "none" {
            "unavailable".to_string()
        } else {
            fp.gpu_model.clone()
        },
        fp.gpu_cu_count,
        fp.gpu_arch,
        fp.vram_bytes as f64 / GIB as f64
    );
    let _ = writeln!(
        s,
        "  PCIe link: {} | max along path: {} | GPU endpoint reports: {} | driver name: {}",
        fp.pcie_link,
        fp.pcie_max_link,
        fp.pcie_endpoint_link,
        fp.gpu_driver_name
    );
    let _ = writeln!(
        s,
        "  ROCm {} | HIP driver {} | kernel/OS {}",
        fp.rocm_version,
        fp.hip_driver_version,
        fp.kernel_release
    );
    let _ = writeln!(
        s,
        "  RAM: {:.2} GiB total, source: {} | model: {}",
        fp.ram_total_bytes as f64 / GIB as f64,
        fp.ram_speed_source,
        if out.model.path.is_some() {
            format!(
                "{} ({:.2} GiB experts, {} tensors, {})",
                out.model.path.as_deref().unwrap_or(""),
                out.model.expert_total_bytes as f64 / GIB as f64,
                out.model.expert_tensors,
                out.model.architecture
            )
        } else {
            "not given (SSD skipped; Nano default budgets)".to_string()
        }
    );
    let _ = writeln!(s);

    // --- CPU -------------------------------------------------------------
    match &out.cpu {
        Some(cpu) => {
            if let Some(ch) = &cpu.choice {
                let r1 = ch.r1_gbs;
                let r32 = ch.r32_gbs;
                let _ = writeln!(
                    s,
                    "CPU expert (IQ2_S 2.09 MB): 1 token {} GB/s ({} us) | 4 tokens {} GB/s ({} us)",
                    gbs2(r1),
                    us(expert_us(r1)),
                    gbs2(r32),
                    us(expert_us(r32))
                );
                let _ = writeln!(
                    s,
                    "  best: {} x {} threads — {}",
                    ch.kernel, ch.threads, ch.reason
                );
            } else {
                let _ = writeln!(s, "CPU expert: no usable kernel measured");
            }
            let mut facts = String::new();
            for c in &cpu.configs {
                let _ = write!(
                    facts,
                    "{}x{}={} ",
                    c.kernel,
                    c.threads,
                    gbs2(c.r1.best_gbs)
                );
            }
            if !facts.is_empty() {
                let _ = writeln!(s, "  thread sweep (1-token GB/s): {}", facts.trim_end());
            }
            let verified = cpu
                .verified
                .iter()
                .map(|(k, ok)| format!("{k}:{}", if *ok { "ok" } else { "FAIL" }))
                .collect::<Vec<_>>()
                .join(", ");
            let unavailable = if cpu.unavailable_kernels.is_empty() {
                "none".to_string()
            } else {
                cpu.unavailable_kernels.join(",")
            };
            let _ = writeln!(
                s,
                "  kernels: {} | not on this CPU: {}",
                verified, unavailable
            );
            let _ = writeln!(
                s,
                "  R is IQ2_S block decode+dot only (no expert row-end sum/activation); the final expert kernel is not measured here"
            );
            let samples = cpu
                .configs
                .iter()
                .map(|c| {
                    format!(
                        "{}x{}:1t={:.1}% 4t={:.1}%",
                        c.kernel, c.threads, c.r1.spread, c.r32.spread
                    )
                })
                .collect::<Vec<_>>()
                .join(" ");
            let _ = writeln!(s, "  spread (max/min): {}", samples);
        }
        None => {
            let _ = writeln!(s, "CPU expert: not measured");
        }
    }

    // --- RAM -------------------------------------------------------------
    match &out.ram {
        Some(ram) => {
            let samples = ram
                .samples
                .iter()
                .map(|v| gbs2(*v))
                .collect::<Vec<_>>()
                .join("/");
            let _ = writeln!(
                s,
                "RAM read: {} GB/s ({} threads, samples {} GB/s, spread {:.1}%, other CPU {:.1}%)",
                gbs2(ram.best_gbs),
                ram.threads,
                samples,
                ram.spread,
                ram.other_cpu_pct
            );
        }
        None => {
            let _ = writeln!(s, "RAM read: not measured");
        }
    }

    // --- PCIe ------------------------------------------------------------
    match &out.pcie {
        Some(p) => {
            let st_l = p.l_staging.as_ref().map(|x| x.best_gbs);
            let st_s = p.s_staging.as_ref().map(|x| x.best_gbs);
            let _ = writeln!(
                s,
                "PCIe staging path : L {} GB/s ({} us/expert), S {} GB/s = CPU {} + PCIe {}",
                opt_gbs(st_l),
                opt_us(st_l),
                opt_gbs(st_s),
                opt_gbs(p.s_staging_r_gbs),
                opt_gbs(p.s_staging_l_gbs)
            );
            let di_l = p.l_direct.as_ref().map(|x| x.best_gbs);
            let di_s = p.s_direct.as_ref().map(|x| x.best_gbs);
            let _ = writeln!(
                s,
                "PCIe pinned RAM   : L {} GB/s ({} us/expert), S {} GB/s = CPU {} + PCIe {} (pinned {:.0} MiB, ring {})",
                opt_gbs(di_l),
                opt_us(di_l),
                opt_gbs(di_s),
                opt_gbs(p.s_direct_r_gbs),
                opt_gbs(p.s_direct_l_gbs),
                p.pinned_ram_bytes as f64 / (1u64 << 20) as f64,
                p.staging_ring
            );
            let sp = |label: &str, x: Option<&super::gpu::PcieSampleSet>| -> String {
                match x {
                    Some(x) => format!("{label} spread {:.1}%", x.spread),
                    None => format!("{label} n/a"),
                }
            };
            let _ = writeln!(
                s,
                "  {} | {} | {} | {}",
                sp("staging L", p.l_staging.as_ref()),
                sp("staging S", p.s_staging.as_ref()),
                sp("direct L", p.l_direct.as_ref()),
                sp("direct S", p.s_direct.as_ref())
            );
            push_errors(&mut s, "pcie note", &p.errors);
        }
        None => {
            let _ = writeln!(s, "PCIe L/S: not measured");
        }
    }
    match &out.latency {
        Some(l) => match (l.best_us, &l.error) {
            (Some(us_v), _) => {
                let _ = writeln!(
                    s,
                    "GPU<->CPU flag round trip: {:.2} us (samples {}, spread {:.1}%)",
                    us_v,
                    l.samples
                        .iter()
                        .map(|v| format!("{v:.2}"))
                        .collect::<Vec<_>>()
                        .join("/"),
                    l.spread
                );
            }
            (None, Some(e)) => {
                let _ = writeln!(s, "GPU<->CPU flag round trip: unavailable ({e})");
            }
            _ => {
                let _ = writeln!(s, "GPU<->CPU flag round trip: not measured");
            }
        },
        None => {
            let _ = writeln!(s, "GPU<->CPU flag round trip: not measured");
        }
    }

    // --- SSD -------------------------------------------------------------
    match &out.ssd {
        Some(ssd) => {
            let parts: Vec<String> = ssd
                .concurrency
                .iter()
                .map(|c| format!("{} req {} GB/s", c.concurrency, gbs2(c.best_gbs)))
                .collect();
            let _ = writeln!(
                s,
                "SSD {} 2.09 MB random: {} ({} per sample, {:.1} GiB file, spread: {})",
                crate::platform::direct_io_name(),
                parts.join(" | "),
                ssd.requests_per_sample,
                ssd.file_bytes as f64 / GIB as f64,
                ssd.concurrency
                    .iter()
                    .map(|c| format!("c{}={:.1}%", c.concurrency, c.spread))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        None => {
            let _ = writeln!(
                s,
                "SSD {}: skipped",
                crate::platform::direct_io_name()
            );
        }
    }

    let _ = writeln!(s);
    let _ = writeln!(s, "— Startup values —");
    let st = &out.startup;
    let _ = writeln!(
        s,
        "  PCIe share        : {}% [{}] — {}",
        st.pcie_share_pct, st.pcie_path, st.pcie_share_reason
    );
    if let (Some(p), Some(r)) = (&st.pcie_share_staging_pct, &st.pcie_share_staging_reason) {
        let _ = writeln!(s, "    staging rule    : {p}% — {r}");
    }
    if let (Some(p), Some(r)) = (&st.pcie_share_direct_pct, &st.pcie_share_direct_reason) {
        let _ = writeln!(s, "    pinned-RAM rule : {p}% — {r}");
    }
    let _ = writeln!(
        s,
        "  RAM pinning       : {} — {}",
        if st.pin_ram { "yes" } else { "no" },
        st.pin_reason
    );
    let _ = writeln!(
        s,
        "  CPU threads/kernel: {} / {} — {} | {}",
        st.cpu_threads, st.cpu_kernel, st.cpu_threads_reason, st.cpu_kernel_reason
    );
    let _ = writeln!(
        s,
        "  RAM experts       : {:.2} GiB — {}",
        st.ram_experts_gib, st.ram_experts_reason
    );
    let _ = writeln!(
        s,
        "  Prompt bundle     : {} tokens — {}",
        st.prompt_bundle_tokens, st.prompt_bundle_reason
    );
    let _ = writeln!(
        s,
        "  Draft tokens      : {} — {}",
        st.draft_tokens, st.draft_reason
    );
    if !st.overrides_used.is_empty() {
        let _ = writeln!(s, "  Overrides         : {}", st.overrides_used.join(", "));
    }

    // --- Timing / cache / temporary --------------------------------------
    let _ = writeln!(s);
    let _ = writeln!(
        s,
        "Measured this run: {} | reused: {} | elapsed {:.2} s",
        if out.measured.is_empty() {
            "nothing".to_string()
        } else {
            out.measured.join(",")
        },
        if out.reused.is_empty() {
            "nothing".to_string()
        } else {
            out.reused.join(",")
        },
        out.elapsed_secs
    );
    if let (Some(g), Some(pct)) = (out.boot_ram_gbs, out.boot_ram_change_pct) {
        let _ = writeln!(
            s,
            "Boot RAM check: {:.1} GB/s (saved {:.1} GB/s, change {:.1}%){}",
            g,
            out.ram.as_ref().map(|r| r.best_gbs).unwrap_or(0.0),
            pct,
            if out.ram_changed {
                " -> re-measured"
            } else {
                ""
            }
        );
    }
    let _ = writeln!(
        s,
        "Cache: {} ({})",
        out.cache_path,
        if out.cache_loaded {
            "loaded"
        } else {
            "new"
        }
    );
    // Temporary flags: show which items were marked temporary.
    let mut temps: Vec<String> = Vec::new();
    if let Some(cpu) = &out.cpu {
        for c in &cpu.configs {
            if c.r1.temporary || c.r32.temporary {
                temps.push(format!(
                    "cpu {}x{} (spread 1t {:.1}% 4t {:.1}%, other CPU {:.1}%)",
                    c.kernel, c.threads, c.r1.spread, c.r32.spread, c.r1.other_cpu_pct
                ));
            }
        }
    }
    if let Some(ram) = &out.ram {
        if ram.temporary {
            temps.push(format!(
                "ram (spread {:.1}%, other CPU {:.1}%)",
                ram.spread, ram.other_cpu_pct
            ));
        }
    }
    if let Some(p) = &out.pcie {
        for (label, x) in [
            ("l_staging", p.l_staging.as_ref()),
            ("l_direct", p.l_direct.as_ref()),
            ("s_staging", p.s_staging.as_ref()),
            ("s_direct", p.s_direct.as_ref()),
        ] {
            if let Some(x) = x {
                if x.temporary {
                    temps.push(format!(
                        "{label} (spread {:.1}%, other CPU {:.1}%)",
                        x.spread, x.other_cpu_pct
                    ));
                }
            }
        }
    }
    if let Some(l) = &out.latency {
        if l.temporary {
            temps.push(format!("latency (spread {:.1}%)", l.spread));
        }
    }
    if let Some(ssd) = &out.ssd {
        for c in &ssd.concurrency {
            if c.temporary {
                temps.push(format!(
                    "ssd c{} (spread {:.1}%)",
                    c.concurrency, c.spread
                ));
            }
        }
    }
    if temps.is_empty() {
        let _ = writeln!(s, "Temporary measurements: none");
    } else {
        let _ = writeln!(
            s,
            "Temporary measurements (re-measured next boot): {}",
            temps.join("; ")
        );
    }
    for item in &out.skipped {
        let _ = writeln!(s, "Skipped: {item}");
    }
    if let Some((layout, plan)) = nano_plan(out) {
        let _ = writeln!(s);
        let _ = write!(s, "{}", crate::nano::report::format_probe_section(&layout, &plan));
    }
    push_errors(&mut s, "Note", &out.errors);
    s
}

pub fn format_compact(out: &ProbeOutcome) -> String {
    let st = &out.startup;
    let gpu = if out.fingerprint.gpu_model == "none" {
        "no GPU".to_string()
    } else {
        format!(
            "{} ({} CU)",
            out.fingerprint.gpu_model, out.fingerprint.gpu_cu_count
        )
    };
    let mut line = format!(
        "[swik probe] {gpu} | CPU {} thr {} | PCIe share {}% ({}) | RAM experts {:.2} GiB | measured: {} | {:.2} s",
        st.cpu_threads,
        st.cpu_kernel,
        st.pcie_share_pct,
        st.pcie_path,
        st.ram_experts_gib,
        if out.measured.is_empty() {
            "cached".to_string()
        } else {
            out.measured.join(",")
        },
        out.elapsed_secs
    );
    if let Some((_, plan)) = nano_plan(out) {
        line.push_str(" | ");
        line.push_str(&crate::nano::report::format_compact(&plan));
    }
    line
}

pub fn format_json(out: &ProbeOutcome) -> Result<String, String> {
    serde_json::to_string_pretty(out).map_err(|e| format!("serialize probe outcome: {e}"))
}
