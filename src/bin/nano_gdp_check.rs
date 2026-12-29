//! GDP comparison and rollback check.
//!
//! Usage:
//!   nano_gdp_check <Nano.gguf> <pos1-dir> <pos2-dir> <pos3-dir> <pos4-dir> <pos5-dir>
//!                  [--layer <il> ...] [--debug] [--timing]
//!
//! Each capture directory is produced by
//! `nano_cpu --capture-at <pos> --capture-gdp --no-logits`, for one prompt.
//! Position 1 supplies the starting state; positions 2..5 supply four token
//! inputs.  The tool tests decode, verification plus prefix commit, and the
//! long-batch path for every GDP layer (or the layers named by --layer).

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

use swik::gpu::{self, DeviceBuf, GpuEvent, GpuStream};
use swik::nano::cpu::NanoCpuModel;
use swik::nano_gdp::{GdpLayerState, NanoGdpModel};
use swik::nano_gdp::{GdpDebug, GdpDebugToken};

struct Capture {
    files: HashMap<String, PathBuf>,
}

impl Capture {
    fn open(dir: &Path) -> Result<Self, String> {
        let manifest = fs::read_to_string(dir.join("manifest.tsv"))
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let mut files = HashMap::new();
        for line in manifest.lines() {
            let fields: Vec<&str> = line.split('\t').collect();
            if fields.len() == 4 {
                files.insert(fields[0].to_string(), dir.join(fields[3]));
            }
        }
        Ok(Self { files })
    }

    fn f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let path = self
            .files
            .get(name)
            .ok_or_else(|| format!("capture is missing {name}"))?;
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        if bytes.len() % 4 != 0 {
            return Err(format!("{}: byte size is not a multiple of 4", path.display()));
        }
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }
}

fn rel_l2(test: &[f32], reference: &[f32]) -> f64 {
    let mut diff = 0.0f64;
    let mut norm = 0.0f64;
    for (&a, &b) in test.iter().zip(reference.iter()) {
        let av = a as f64;
        let bv = b as f64;
        let d = av - bv;
        diff += d * d;
        norm += bv * bv;
    }
    if norm > 0.0 {
        (diff / norm).sqrt()
    } else {
        diff.sqrt()
    }
}

fn max_abs_diff(test: &[f32], reference: &[f32]) -> f32 {
    test.iter()
        .zip(reference.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

/// Extract the 64 observable rows of each head from the CPU/ggml square state.
fn observable_state(full: &[f32], h: usize) -> Vec<f32> {
    const D: usize = 128;
    const DV: usize = 64;
    let mut out = Vec::with_capacity(h * DV * D);
    for head in 0..h {
        let base = head * D * D;
        out.extend_from_slice(&full[base..base + DV * D]);
    }
    out
}

struct Stat {
    name: &'static str,
    n: usize,
    max_rel: f64,
    max_abs: f32,
    worst: String,
}

impl Stat {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            n: 0,
            max_rel: 0.0,
            max_abs: 0.0,
            worst: String::new(),
        }
    }

    fn add(&mut self, label: String, test: &[f32], reference: &[f32]) -> Result<(), String> {
        if test.len() != reference.len() {
            return Err(format!(
                "{}: length mismatch {} vs {}",
                self.name,
                test.len(),
                reference.len()
            ));
        }
        let r = rel_l2(test, reference);
        let a = max_abs_diff(test, reference);
        self.n += 1;
        if r > self.max_rel {
            self.max_rel = r;
            self.max_abs = a;
            self.worst = label;
        }
        Ok(())
    }

    fn print(&self) {
        println!(
            "  {:<24} | n={:<6} | max_rel_l2={:.6e} | max_abs={:.6e} | worst: {}",
            self.name, self.n, self.max_rel, self.max_abs, self.worst
        );
    }
}

struct Exact {
    name: &'static str,
    n: usize,
    fails: usize,
    first: String,
}

impl Exact {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            n: 0,
            fails: 0,
            first: String::new(),
        }
    }

    fn add(&mut self, label: String, a: &[f32], b: &[f32]) {
        self.n += 1;
        let same = a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits());
        if !same {
            self.fails += 1;
            if self.first.is_empty() {
                self.first = label;
            }
        }
    }

    fn print(&self) {
        if self.fails == 0 {
            println!("  {:<28} | n={:<6} | ok", self.name, self.n);
        } else {
            println!(
                "  {:<28} | n={:<6} | FAIL {} | first: {}",
                self.name, self.n, self.fails, self.first
            );
        }
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn time_commit_prefix(
    model: &NanoGdpModel,
    layer: usize,
    x: &DeviceBuf<f32>,
    t: usize,
    k: usize,
    state: &mut GdpLayerState,
    stream: &GpuStream,
    reps: usize,
) -> Result<f64, String> {
    for _ in 0..2 {
        let mut plan = model.prepare_verify(layer, x, t, state, stream)?;
        model.commit_verify_prefix(layer, &mut plan, k, state, stream)?;
    }
    stream.sync()?;
    let mut total = 0.0f64;
    for _ in 0..reps {
        let mut plan = model.prepare_verify(layer, x, t, state, stream)?;
        let e0 = GpuEvent::new()?;
        let e1 = GpuEvent::new()?;
        e0.record(Some(stream))?;
        model.commit_verify_prefix(layer, &mut plan, k, state, stream)?;
        e1.record(Some(stream))?;
        stream.sync()?;
        total += GpuEvent::elapsed_ms(&e0, &e1)? as f64;
    }
    Ok(total / reps as f64)
}

fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let mut positional = Vec::new();
    let mut wanted_layers = Vec::new();
    let mut debug = false;
    let mut timing = false;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--layer" => {
                wanted_layers.push(
                    args.next()
                        .ok_or("missing value for --layer")?
                        .parse::<usize>()
                        .map_err(|_| "invalid --layer value")?,
                );
            }
            "--debug" => debug = true,
            "--timing" => timing = true,
            other if other.starts_with("--") => {
                return Err(format!("unknown argument {other}"));
            }
            other => positional.push(other.to_string()),
        }
    }
    if positional.len() != 6 {
        return Err(
            "usage: nano_gdp_check <Nano.gguf> <pos1-dir> <pos2-dir> <pos3-dir> <pos4-dir> <pos5-dir> [--layer <il>]"
                .into(),
        );
    }
    let model_path = PathBuf::from(&positional[0]);
    let caps: Vec<Capture> = positional[1..]
        .iter()
        .map(|p| Capture::open(Path::new(p)))
        .collect::<Result<Vec<_>, _>>()?;

    let dev = gpu::init_device(0)?;
    let stream = GpuStream::new()?;
    println!(
        "[nano_gdp_check] {} ({}) | loading Nano CPU model...",
        dev.name, dev.arch
    );
    let cpu = NanoCpuModel::open(&model_path)?;
    println!("[nano_gdp_check] loading GDP weights...");
    let model = NanoGdpModel::from_cpu(&cpu, &stream)?;
    let h = model.h;
    let d = model.d;
    let dv = model.dv;
    let r = model.r;
    let e = model.cfg.n_embd;
    let full_state_n = h * d * d;
    let conv_n = (model.kernel - 1) * model.channels;
    println!(
        "[nano_gdp_check] GDP h={h} d={d} dv={dv} r={r} channels={} layers={}",
        model.channels,
        model.layers.iter().filter(|l| l.is_some()).count()
    );

    let mut layers: Vec<usize> = if wanted_layers.is_empty() {
        (0..model.cfg.n_layer).filter(|&il| model.is_gdp(il)).collect()
    } else {
        wanted_layers
    };
    for &il in &layers {
        if !model.is_gdp(il) {
            return Err(format!("layer {il} is not a GDP layer"));
        }
    }
    layers.sort_unstable();
    layers.dedup();

    if debug {
        let mut stats = [
            ("gdp_q_raw", Stat::new("gdp_q_raw")),
            ("gdp_k_raw", Stat::new("gdp_k_raw")),
            ("gdp_v_raw", Stat::new("gdp_v_raw")),
            ("gdp_beta_lin", Stat::new("gdp_beta_lin")),
            ("gdp_alpha_lin", Stat::new("gdp_alpha_lin")),
            ("gdp_q_norm", Stat::new("gdp_q_norm")),
            ("gdp_k_norm", Stat::new("gdp_k_norm")),
            ("gdp_v", Stat::new("gdp_v")),
            ("gdp_beta", Stat::new("gdp_beta")),
            ("gdp_g", Stat::new("gdp_g")),
            ("gdp_out", Stat::new("gdp_out")),
            ("gdp_gated_norm", Stat::new("gdp_gated_norm")),
            ("attn_update", Stat::new("attn_update")),
        ];
        for &il in &layers {
            let x = caps[1].f32(&format!("attn_norm_out-{il}"))?;
            let x_dev = DeviceBuf::from_slice(&x, Some(&stream))?;
            let st = observable_state(&caps[0].f32(&format!("gdp_state-{il}"))?, h);
            let cv = caps[0].f32(&format!("gdp_conv-{il}"))?;
            let mut state =
                GdpLayerState::new_zeroed(h, model.kernel, model.channels, &stream)?;
            state.load_state(&st, &cv, &stream)?;
            let dbg: GdpDebug = model.debug_prepare(il, &x_dev, &mut state, &stream)?;
            let pairs: [(&str, &DeviceBuf<f32>); 10] = [
                ("gdp_q_raw", &dbg.q_raw),
                ("gdp_k_raw", &dbg.k_raw),
                ("gdp_v_raw", &dbg.v_raw),
                ("gdp_beta_lin", &dbg.beta_lin),
                ("gdp_alpha_lin", &dbg.alpha_lin),
                ("gdp_q_norm", &dbg.q_norm),
                ("gdp_k_norm", &dbg.k_norm),
                ("gdp_v", &dbg.v),
                ("gdp_beta", &dbg.beta),
                ("gdp_g", &dbg.g),
            ];
            for (i, (name, buf)) in pairs.iter().enumerate() {
                let gpu = buf.to_vec(Some(&stream))?;
                let cpu = caps[1].f32(&format!("{name}-{il}"))?;
                stats[i].1.add(format!("layer {il} pos 2"), &gpu, &cpu)?;
            }
            let dbg_token: GdpDebugToken =
                model.debug_token(il, &x_dev, &mut state, &stream)?;
            let tail: [(&str, &DeviceBuf<f32>); 3] = [
                ("gdp_out", &dbg_token.gdp_out),
                ("gdp_gated_norm", &dbg_token.gated),
                ("attn_update", &dbg_token.update),
            ];
            for (i, (name, buf)) in tail.iter().enumerate() {
                let gpu = buf.to_vec(Some(&stream))?;
                let cpu = caps[1].f32(&format!("{name}-{il}"))?;
                stats[10 + i].1.add(format!("layer {il} pos 2"), &gpu, &cpu)?;
            }
        }
        println!("\n[debug prepped intermediates, position 2]");
        for (_, stat) in &stats {
            stat.print();
        }
        return Ok(());
    }

    if timing {
        let il = layers[0];
        let x = caps[1].f32(&format!("attn_norm_out-{il}"))?;
        let mut x4_host = Vec::with_capacity(4 * e);
        for p in 1..5 {
            x4_host.extend_from_slice(&caps[p].f32(&format!("attn_norm_out-{il}"))?);
        }
        let x8_host = [x4_host.clone(), x4_host.clone()].concat();
        let x4 = DeviceBuf::from_slice(&x4_host, Some(&stream))?;
        let x8 = DeviceBuf::from_slice(&x8_host, Some(&stream))?;
        let x1 = DeviceBuf::from_slice(&x, Some(&stream))?;
        let st = observable_state(&caps[0].f32(&format!("gdp_state-{il}"))?, h);
        let cv = caps[0].f32(&format!("gdp_conv-{il}"))?;
        let mut state =
            GdpLayerState::new_zeroed(h, model.kernel, model.channels, &stream)?;
        state.load_state(&st, &cv, &stream)?;

        let time_ms = |warm: usize,
                       reps: usize,
                       f: &mut dyn FnMut() -> Result<(), String>|
         -> Result<f64, String> {
            for _ in 0..warm {
                f()?;
            }
            stream.sync()?;
            let e0 = GpuEvent::new()?;
            let e1 = GpuEvent::new()?;
            e0.record(Some(&stream))?;
            for _ in 0..reps {
                f()?;
            }
            e1.record(Some(&stream))?;
            stream.sync()?;
            Ok(GpuEvent::elapsed_ms(&e0, &e1)? as f64 / reps as f64)
        };

        // Raise the GPU clock before timing the small kernels.
        for _ in 0..20 {
            let _ = model.decode(il, &x1, &mut state, &stream)?;
        }
        stream.sync()?;

        let decode_ms = time_ms(2, 10, &mut || {
            let _ = model.decode(il, &x1, &mut state, &stream)?;
            Ok(())
        })?;

        let verify4_ms = time_ms(1, 3, &mut || {
            let _ = model.prepare_verify(il, &x4, 4, &mut state, &stream)?;
            Ok(())
        })?;
        let verify8_ms = time_ms(1, 3, &mut || {
            let _ = model.prepare_verify(il, &x8, 8, &mut state, &stream)?;
            Ok(())
        })?;

        let commit4_ms =
            time_commit_prefix(&model, il, &x4, 4, 4, &mut state, &stream, 10)?;
        let commit8_ms =
            time_commit_prefix(&model, il, &x8, 8, 8, &mut state, &stream, 10)?;

        let mut long_ms = Vec::new();
        for &t in &[4usize, 64, 256, 1024] {
            let mut host = Vec::with_capacity(t * e);
            while host.len() < t * e {
                let take = (t * e - host.len()).min(x4_host.len());
                host.extend_from_slice(&x4_host[..take]);
            }
            let xd = DeviceBuf::from_slice(&host, Some(&stream))?;
            let mut reps = 5;
            if t >= 256 {
                reps = 2;
            }
            let ms = time_ms(1, reps, &mut || {
                let _ = model.long_batch(il, &xd, t, &mut state, &stream)?;
                Ok(())
            })?;
            long_ms.push((t, ms));
        }

        println!("\n[timing, layer {il}, full GDP layer path, ms/call]");
        println!("  decode T=1                         : {decode_ms:9.4}");
        println!(
            "  verify prepare T=4                 : {verify4_ms:9.4} ({:.4} ms/token)",
            verify4_ms / 4.0
        );
        println!(
            "  verify prepare T=8                 : {verify8_ms:9.4} ({:.4} ms/token)",
            verify8_ms / 8.0
        );
        println!(
            "  commit prefix k=4 (prep+apply)     : {commit4_ms:9.4} ({:.4} ms/token)",
            commit4_ms / 4.0
        );
        println!(
            "  commit prefix k=8 (prep+apply)     : {commit8_ms:9.4} ({:.4} ms/token)",
            commit8_ms / 8.0
        );
        for (t, ms) in &long_ms {
            println!(
                "  long batch T={t:<4}                  : {ms:9.4} ({:.4} ms/token)",
                ms / *t as f64
            );
        }
        println!(
            "  note: full path includes per-call workspace allocation; decode = 1 token."
        );
        return Ok(());
    }

    let mut s_decode_upd = Stat::new("decode_update");
    let mut s_decode_state = Stat::new("decode_state");
    let mut s_decode_conv = Stat::new("decode_conv");
    let mut s_verify_upd = Stat::new("verify_update");
    let mut s_verify_state = Stat::new("verify_scratch_state");
    let mut s_verify_conv = Stat::new("verify_scratch_conv");
    let mut s_commit_state = Stat::new("commit_state");
    let mut s_commit_conv = Stat::new("commit_conv");
    let mut s_long_upd = Stat::new("long_update");
    let mut s_long_state = Stat::new("long_state");
    let mut s_long_conv = Stat::new("long_conv");
    let mut e_verify_upd = Exact::new("verify upd == decode");
    let mut e_scratch_state = Exact::new("scratch state == decode4");
    let mut e_scratch_conv = Exact::new("scratch conv == decode4");
    let mut e_commit_state = Exact::new("commit state == decode k");
    let mut e_commit_conv = Exact::new("commit conv == decode k");
    let mut e_long_upd = Exact::new("long upd == decode");
    let mut e_long_state = Exact::new("long state == decode4");
    let mut e_long_conv = Exact::new("long conv == decode4");
    let mut e_long64_upd = Exact::new("long64 upd == decode64");
    let mut e_long64_state = Exact::new("long64 state == decode64");
    let mut e_long64_conv = Exact::new("long64 conv == decode64");
    let mut e_verify8_upd = Exact::new("verify8 upd == decode8");
    let mut e_verify8_scratch_state = Exact::new("verify8 scratch state");
    let mut e_verify8_scratch_conv = Exact::new("verify8 scratch conv");
    let mut e_commit8_state = Exact::new("commit8 state == decode k");
    let mut e_commit8_conv = Exact::new("commit8 conv == decode k");
    let mut e_verify_real_state = Exact::new("verify real state unchanged");
    let mut e_verify_real_conv = Exact::new("verify real conv unchanged");
    let mut e_seq3_state = Exact::new("verify->commit3->decode state");
    let mut e_seq3_conv = Exact::new("verify->commit3->decode conv");
    let mut e_seq4_state = Exact::new("verify->commit4->decode state");
    let mut e_seq4_conv = Exact::new("verify->commit4->decode conv");
    let mut guard_checks = 0usize;

    for &il in &layers {
        let mut cpu_x = Vec::with_capacity(4);
        let mut cpu_upd = Vec::with_capacity(4);
        for p in 1..5 {
            cpu_x.push(caps[p].f32(&format!("attn_norm_out-{il}"))?);
            cpu_upd.push(caps[p].f32(&format!("attn_update-{il}"))?);
        }
        let mut cpu_state = Vec::with_capacity(5);
        let mut cpu_conv = Vec::with_capacity(5);
        for p in 0..5 {
            let st = caps[p].f32(&format!("gdp_state-{il}"))?;
            let cv = caps[p].f32(&format!("gdp_conv-{il}"))?;
            if st.len() != full_state_n || cv.len() != conv_n {
                return Err(format!(
                    "layer {il} pos {p}: CPU state/conv sizes {} / {}, expected {full_state_n} / {conv_n}",
                    st.len(),
                    cv.len()
                ));
            }
            cpu_state.push(observable_state(&st, h));
            cpu_conv.push(cv);
        }
        let mut x4_cpu = Vec::with_capacity(4 * e);
        for x in &cpu_x {
            if x.len() != e {
                return Err(format!(
                    "layer {il}: attn_norm_out has {} values, expected {e}",
                    x.len()
                ));
            }
            x4_cpu.extend_from_slice(x);
        }
        let x4 = DeviceBuf::from_slice(&x4_cpu, Some(&stream))?;
        let mut x_tok = Vec::with_capacity(4);
        for p in 0..4 {
            x_tok.push(DeviceBuf::from_slice(
                &cpu_x[p],
                Some(&stream),
            )?);
        }
        let mut state =
            GdpLayerState::new_zeroed(h, model.kernel, model.channels, &stream)?;

        // Decode: four separate one-token calls.  decode_states[0] is the
        // starting state, [k] is the state after k tokens.
        let mut decode_updates: Vec<Vec<f32>> = Vec::new();
        let mut decode_states: Vec<Vec<f32>> = vec![cpu_state[0].clone()];
        let mut decode_convs: Vec<Vec<f32>> = vec![cpu_conv[0].clone()];
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        for p in 0..4 {
            let upd = model.decode(il, &x_tok[p], &mut state, &stream)?;
            let upd_host = upd.to_vec(Some(&stream))?;
            s_decode_upd.add(
                format!("layer {il} pos {}", p + 2),
                &upd_host,
                &cpu_upd[p],
            )?;
            decode_updates.push(upd_host);
            let st = state.read_state(&stream)?;
            let cv = state.read_conv(&stream)?;
            s_decode_state.add(
                format!("layer {il} pos {}", p + 2),
                &st,
                &cpu_state[p + 1],
            )?;
            s_decode_conv.add(
                format!("layer {il} pos {}", p + 2),
                &cv,
                &cpu_conv[p + 1],
            )?;
            decode_states.push(st);
            decode_convs.push(cv);
        }

        // Verify: tentative four-token pass on scratch state, then commits of
        // 0..4 tokens to a freshly-reset real state.
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        let plan = model.prepare_verify(il, &x4, 4, &mut state, &stream)?;
        let tentative_updates = plan.updates.to_vec(Some(&stream))?;
        for p in 0..4 {
            s_verify_upd.add(
                format!("layer {il} pos {}", p + 2),
                &tentative_updates[p * e..(p + 1) * e],
                &cpu_upd[p],
            )?;
            e_verify_upd.add(
                format!("layer {il} pos {}", p + 2),
                &tentative_updates[p * e..(p + 1) * e],
                &decode_updates[p],
            );
        }
        let scratch_state = plan.read_scratch_state(&stream)?;
        let scratch_conv = plan.read_scratch_conv(&stream)?;
        s_verify_state.add(format!("layer {il} 4 tokens"), &scratch_state, &cpu_state[4])?;
        s_verify_conv.add(format!("layer {il} 4 tokens"), &scratch_conv, &cpu_conv[4])?;
        e_scratch_state.add(format!("layer {il}"), &scratch_state, &decode_states[4]);
        e_scratch_conv.add(format!("layer {il}"), &scratch_conv, &decode_convs[4]);
        let real_state_after_verify = state.read_state(&stream)?;
        let real_conv_after_verify = state.read_conv(&stream)?;
        e_verify_real_state.add(
            format!("layer {il} 4-token verify"),
            &real_state_after_verify,
            &cpu_state[0],
        );
        e_verify_real_conv.add(
            format!("layer {il} 4-token verify"),
            &real_conv_after_verify,
            &cpu_conv[0],
        );
        for k in 0..=4usize {
            state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
            let mut prefix_plan =
                model.prepare_verify(il, &x4, 4, &mut state, &stream)?;
            model.commit_verify_prefix(il, &mut prefix_plan, k, &mut state, &stream)?;
            if il == layers[0] && k == 4 {
                if model
                    .commit_verify_prefix(il, &mut prefix_plan, 1, &mut state, &stream)
                    .is_ok()
                {
                    return Err("double commit of a verification plan was accepted".into());
                }
                guard_checks += 1;
            }
            let st = state.read_state(&stream)?;
            let cv = state.read_conv(&stream)?;
            s_commit_state.add(
                format!("layer {il} k={k}"),
                &st,
                &cpu_state[k],
            )?;
            s_commit_conv.add(
                format!("layer {il} k={k}"),
                &cv,
                &cpu_conv[k],
            )?;
            e_commit_state.add(format!("layer {il} k={k}"), &st, &decode_states[k]);
            e_commit_conv.add(format!("layer {il} k={k}"), &cv, &decode_convs[k]);
        }
        if il == layers[0] {
            state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
            let mut stale_plan =
                model.prepare_verify(il, &x4, 4, &mut state, &stream)?;
            state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
            if model
                .commit_verify_prefix(il, &mut stale_plan, 1, &mut state, &stream)
                .is_ok()
            {
                return Err("commit of a stale verification plan was accepted".into());
            }
            guard_checks += 1;

            state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
            let mut zero_plan =
                model.prepare_verify(il, &x4, 4, &mut state, &stream)?;
            model.commit_verify_prefix(il, &mut zero_plan, 0, &mut state, &stream)?;
            if model
                .commit_verify_prefix(il, &mut zero_plan, 4, &mut state, &stream)
                .is_ok()
            {
                return Err("commit(0) did not consume the verification plan".into());
            }
            guard_checks += 1;
        }

        // Realistic verify flow without reloading between prepare, commit and
        // the next decode: accept 3 tokens then decode the fourth, and accept
        // all 4 then decode a fifth.
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        let mut seq3_plan = model.prepare_verify(il, &x4, 4, &mut state, &stream)?;
        model.commit_verify_prefix(il, &mut seq3_plan, 3, &mut state, &stream)?;
        let _ = model.decode(il, &x_tok[3], &mut state, &stream)?;
        let seq3_state = state.read_state(&stream)?;
        let seq3_conv = state.read_conv(&stream)?;
        e_seq3_state.add(format!("layer {il}"), &seq3_state, &decode_states[4]);
        e_seq3_conv.add(format!("layer {il}"), &seq3_conv, &decode_convs[4]);

        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        let mut seq4_plan = model.prepare_verify(il, &x4, 4, &mut state, &stream)?;
        model.commit_verify_prefix(il, &mut seq4_plan, 4, &mut state, &stream)?;
        let _ = model.decode(il, &x_tok[0], &mut state, &stream)?;
        let seq4_state = state.read_state(&stream)?;
        let seq4_conv = state.read_conv(&stream)?;
        state.load_state(&decode_states[4], &decode_convs[4], &stream)?;
        let _ = model.decode(il, &x_tok[0], &mut state, &stream)?;
        let seq4_ref_state = state.read_state(&stream)?;
        let seq4_ref_conv = state.read_conv(&stream)?;
        e_seq4_state.add(format!("layer {il}"), &seq4_state, &seq4_ref_state);
        e_seq4_conv.add(format!("layer {il}"), &seq4_conv, &seq4_ref_conv);

        // Long path: all four tokens in one call.
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        let long_upd = model.long_batch(il, &x4, 4, &mut state, &stream)?;
        let long_upd_host = long_upd.to_vec(Some(&stream))?;
        for p in 0..4 {
            s_long_upd.add(
                format!("layer {il} pos {}", p + 2),
                &long_upd_host[p * e..(p + 1) * e],
                &cpu_upd[p],
            )?;
            e_long_upd.add(
                format!("layer {il} pos {}", p + 2),
                &long_upd_host[p * e..(p + 1) * e],
                &decode_updates[p],
            );
        }
        let long_state = state.read_state(&stream)?;
        let long_conv = state.read_conv(&stream)?;
        s_long_state.add(format!("layer {il} 4 tokens"), &long_state, &cpu_state[4])?;
        s_long_conv.add(format!("layer {il} 4 tokens"), &long_conv, &cpu_conv[4])?;
        e_long_state.add(format!("layer {il}"), &long_state, &decode_states[4]);
        e_long_conv.add(format!("layer {il}"), &long_conv, &decode_convs[4]);

        // A 64-token long chunk against 64 decode calls, using the four
        // captured inputs repeated.  This exercises the long register path
        // beyond the four-token correctness prefix.
        let mut x64_cpu = Vec::with_capacity(16 * x4_cpu.len());
        for _ in 0..16 {
            x64_cpu.extend_from_slice(&x4_cpu);
        }
        let x64 = DeviceBuf::from_slice(&x64_cpu, Some(&stream))?;
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        let long64_upd = model.long_batch(il, &x64, 64, &mut state, &stream)?;
        let long64_upd_host = long64_upd.to_vec(Some(&stream))?;
        let long64_state = state.read_state(&stream)?;
        let long64_conv = state.read_conv(&stream)?;
        let mut decode64_updates = Vec::with_capacity(64 * e);
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        for t in 0..64usize {
            let upd = model.decode(il, &x_tok[t % 4], &mut state, &stream)?;
            let upd_host = upd.to_vec(Some(&stream))?;
            decode64_updates.extend_from_slice(&upd_host);
        }
        let decode64_state = state.read_state(&stream)?;
        let decode64_conv = state.read_conv(&stream)?;
        for t in 0..64usize {
            e_long64_upd.add(
                format!("layer {il} token {t}"),
                &long64_upd_host[t * e..(t + 1) * e],
                &decode64_updates[t * e..(t + 1) * e],
            );
        }
        e_long64_state.add(format!("layer {il}"), &long64_state, &decode64_state);
        e_long64_conv.add(format!("layer {il}"), &long64_conv, &decode64_conv);

        // Verification at the top of its 2..8 token range.
        let x8_cpu = [x4_cpu.clone(), x4_cpu.clone()].concat();
        let x8 = DeviceBuf::from_slice(&x8_cpu, Some(&stream))?;
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        let plan8 = model.prepare_verify(il, &x8, 8, &mut state, &stream)?;
        let verify8_updates = plan8.updates.to_vec(Some(&stream))?;
        let verify8_scratch_state = plan8.read_scratch_state(&stream)?;
        let verify8_scratch_conv = plan8.read_scratch_conv(&stream)?;
        let real8_state = state.read_state(&stream)?;
        let real8_conv = state.read_conv(&stream)?;
        e_verify_real_state.add(
            format!("layer {il} 8-token verify"),
            &real8_state,
            &cpu_state[0],
        );
        e_verify_real_conv.add(
            format!("layer {il} 8-token verify"),
            &real8_conv,
            &cpu_conv[0],
        );
        let mut decode8_updates = Vec::with_capacity(8 * e);
        let mut decode8_states = vec![cpu_state[0].clone()];
        let mut decode8_convs = vec![cpu_conv[0].clone()];
        state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
        for t in 0..8usize {
            let upd = model.decode(il, &x_tok[t % 4], &mut state, &stream)?;
            decode8_updates.extend_from_slice(&upd.to_vec(Some(&stream))?);
            decode8_states.push(state.read_state(&stream)?);
            decode8_convs.push(state.read_conv(&stream)?);
        }
        for t in 0..8usize {
            e_verify8_upd.add(
                format!("layer {il} token {t}"),
                &verify8_updates[t * e..(t + 1) * e],
                &decode8_updates[t * e..(t + 1) * e],
            );
        }
        e_verify8_scratch_state.add(
            format!("layer {il}"),
            &verify8_scratch_state,
            &decode8_states[8],
        );
        e_verify8_scratch_conv.add(
            format!("layer {il}"),
            &verify8_scratch_conv,
            &decode8_convs[8],
        );
        for k in 0..=8usize {
            state.load_state(&cpu_state[0], &cpu_conv[0], &stream)?;
            let mut prefix8_plan =
                model.prepare_verify(il, &x8, 8, &mut state, &stream)?;
            model.commit_verify_prefix(il, &mut prefix8_plan, k, &mut state, &stream)?;
            let st = state.read_state(&stream)?;
            let cv = state.read_conv(&stream)?;
            e_commit8_state.add(format!("layer {il} k={k}"), &st, &decode8_states[k]);
            e_commit8_conv.add(format!("layer {il} k={k}"), &cv, &decode8_convs[k]);
        }

        let exact_fail = e_verify_upd.fails
            + e_scratch_state.fails
            + e_scratch_conv.fails
            + e_commit_state.fails
            + e_commit_conv.fails
            + e_long_upd.fails
            + e_long_state.fails
            + e_long_conv.fails
            + e_long64_upd.fails
            + e_long64_state.fails
            + e_long64_conv.fails
            + e_verify8_upd.fails
            + e_verify8_scratch_state.fails
            + e_verify8_scratch_conv.fails
            + e_commit8_state.fails
            + e_commit8_conv.fails
            + e_verify_real_state.fails
            + e_verify_real_conv.fails
            + e_seq3_state.fails
            + e_seq3_conv.fails
            + e_seq4_state.fails
            + e_seq4_conv.fails;
        println!(
            "layer {il}: decode_update={:.3e} decode_state={:.3e} verify_state={:.3e} commit_state={:.3e} long_state={:.3e} exact_fail={exact_fail}",
            s_decode_upd.max_rel,
            s_decode_state.max_rel,
            s_verify_state.max_rel,
            s_commit_state.max_rel,
            s_long_state.max_rel
        );
    }

    println!("\n[CPU comparison]");
    s_decode_upd.print();
    s_decode_state.print();
    s_decode_conv.print();
    s_verify_upd.print();
    s_verify_state.print();
    s_verify_conv.print();
    s_commit_state.print();
    s_commit_conv.print();
    s_long_upd.print();
    s_long_state.print();
    s_long_conv.print();
    println!("\n[bitwise]");
    e_verify_upd.print();
    e_scratch_state.print();
    e_scratch_conv.print();
    e_commit_state.print();
    e_commit_conv.print();
    e_long_upd.print();
    e_long_state.print();
    e_long_conv.print();
    e_long64_upd.print();
    e_long64_state.print();
    e_long64_conv.print();
    e_verify8_upd.print();
    e_verify8_scratch_state.print();
    e_verify8_scratch_conv.print();
    e_commit8_state.print();
    e_commit8_conv.print();
    e_verify_real_state.print();
    e_verify_real_conv.print();
    e_seq3_state.print();
    e_seq3_conv.print();
    e_seq4_state.print();
    e_seq4_conv.print();
    println!("  rollback API guards rejected  | n={:<6} | double-commit and stale-plan", guard_checks);

    let fails = e_verify_upd.fails
        + e_scratch_state.fails
        + e_scratch_conv.fails
        + e_commit_state.fails
        + e_commit_conv.fails
        + e_long_upd.fails
        + e_long_state.fails
        + e_long_conv.fails
        + e_long64_upd.fails
        + e_long64_state.fails
        + e_long64_conv.fails
        + e_verify8_upd.fails
        + e_verify8_scratch_state.fails
        + e_verify8_scratch_conv.fails
        + e_commit8_state.fails
        + e_commit8_conv.fails
        + e_verify_real_state.fails
        + e_verify_real_conv.fails
        + e_seq3_state.fails
        + e_seq3_conv.fails
        + e_seq4_state.fails
        + e_seq4_conv.fails;
    if fails != 0 {
        return Err(format!("{fails} bitwise GDP checks failed"));
    }
    println!("\nNANO GDP CHECK DONE");
    Ok(())
}
