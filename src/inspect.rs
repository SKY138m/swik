//! Per-layer / per-stage tensor inspector and golden-reference dumper.
//!
//! This module exists specifically so that when we later build HIP C++ kernels
//! for RDNA4 one by one, we can extract the exact CPU f32 activations at any
//! layer and stage (as raw little-endian `.f32` files + `manifest.json` + live
//! summary statistics) and diff GPU kernel outputs against them.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

/// Controls which steps and layers are recorded / printed / dumped.
pub struct Inspector {
    /// Print compact stats to stderr during the selected step.
    pub trace: bool,
    /// Optional directory to write raw `.f32` tensor dumps and `manifest.json`.
    pub dump_dir: Option<PathBuf>,
    /// Which forward step (`pos`) to inspect/dump (`None` = every step).
    pub target_step: Option<usize>,
    /// Which layers to inspect/dump (`None` = all layers).
    pub target_layers: Option<HashSet<usize>>,
    /// Metadata records collected for `manifest.json`.
    records: Vec<DumpRecord>,
}

struct DumpRecord {
    step: usize,
    layer: Option<usize>,
    name: String,
    shape: Vec<usize>,
    file: String,
    min: f32,
    max: f32,
    mean: f32,
    l2_norm: f32,
    first4: Vec<f32>,
}

impl Inspector {
    pub fn disabled() -> Self {
        Self {
            trace: false,
            dump_dir: None,
            target_step: None,
            target_layers: None,
            records: Vec::new(),
        }
    }

    pub fn new(
        trace: bool,
        dump_dir: Option<PathBuf>,
        target_step: Option<usize>,
        target_layers: Option<HashSet<usize>>,
    ) -> Result<Self, String> {
        if let Some(ref dir) = dump_dir {
            fs::create_dir_all(dir)
                .map_err(|e| format!("failed to create dump dir {}: {e}", dir.display()))?;
        }
        Ok(Self {
            trace,
            dump_dir,
            target_step,
            target_layers,
            records: Vec::new(),
        })
    }

    #[inline]
    pub fn is_active(&self) -> bool {
        self.trace || self.dump_dir.is_some()
    }

    #[inline]
    fn should_record(&self, step: usize, layer: Option<usize>) -> bool {
        if !self.is_active() {
            return false;
        }
        if let Some(ts) = self.target_step {
            if step != ts {
                return false;
            }
        }
        if let (Some(allowed), Some(l)) = (&self.target_layers, layer) {
            if !allowed.contains(&l) {
                return false;
            }
        }
        true
    }

    /// Record an activation tensor at `(step, layer, name)`.
    pub fn record(&mut self, step: usize, layer: Option<usize>, name: &str, shape: &[usize], data: &[f32]) {
        if !self.should_record(step, layer) {
            return;
        }

        let (min, max, mean, l2_norm) = tensor_stats(data);
        let first4: Vec<f32> = data.iter().copied().take(4).collect();

        let tag = match layer {
            Some(l) => format!("step{step:04}_L{l:02}_{name}"),
            None => format!("step{step:04}_{name}"),
        };

        if self.trace {
            eprintln!(
                "[inspect] {tag:<34} shape={shape:?} min={min:+.5} max={max:+.5} mean={mean:+.5} l2={l2_norm:.4} first4={first4:.4?}"
            );
        }

        if let Some(ref dir) = self.dump_dir {
            let filename = format!("{tag}.f32");
            let full_path = dir.join(&filename);
            if let Err(e) = write_f32_bin(&full_path, data) {
                eprintln!("[inspect] warning: failed to write {}: {e}", full_path.display());
            } else {
                self.records.push(DumpRecord {
                    step,
                    layer,
                    name: name.to_string(),
                    shape: shape.to_vec(),
                    file: filename,
                    min,
                    max,
                    mean,
                    l2_norm,
                    first4,
                });
            }
        }
    }

    /// Flush `manifest.json` if a dump directory was configured.
    pub fn finish(&self) -> Result<(), String> {
        let Some(ref dir) = self.dump_dir else {
            return Ok(());
        };
        let manifest_path = dir.join("manifest.json");
        let mut f = File::create(&manifest_path)
            .map_err(|e| format!("failed to create {}: {e}", manifest_path.display()))?;

        writeln!(f, "[").map_err(|e| e.to_string())?;
        for (idx, r) in self.records.iter().enumerate() {
            let comma = if idx + 1 == self.records.len() { "" } else { "," };
            let layer_json = match r.layer {
                Some(l) => l.to_string(),
                None => "null".to_string(),
            };
            writeln!(
                f,
                "  {{\"step\": {}, \"layer\": {}, \"name\": {:?}, \"shape\": {:?}, \"file\": {:?}, \"min\": {:.7}, \"max\": {:.7}, \"mean\": {:.7}, \"l2_norm\": {:.7}, \"first4\": {:?}}}{comma}",
                r.step, layer_json, r.name, r.shape, r.file, r.min, r.max, r.mean, r.l2_norm, r.first4
            )
            .map_err(|e| e.to_string())?;
        }
        writeln!(f, "]").map_err(|e| e.to_string())?;
        Ok(())
    }
}

fn tensor_stats(data: &[f32]) -> (f32, f32, f32, f32) {
    if data.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mut min = f32::INFINITY;
    let mut max = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    for &v in data {
        if v < min {
            min = v;
        }
        if v > max {
            max = v;
        }
        let vd = v as f64;
        sum += vd;
        sum_sq += vd * vd;
    }
    let mean = (sum / data.len() as f64) as f32;
    let l2_norm = sum_sq.sqrt() as f32;
    (min, max, mean, l2_norm)
}

fn write_f32_bin(path: &Path, data: &[f32]) -> std::io::Result<()> {
    let mut f = File::create(path)?;
    let mut buf = Vec::with_capacity(data.len() * 4);
    for &v in data {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    f.write_all(&buf)
}
