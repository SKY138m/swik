//! Save the model state at the end of a prompt and load it again, so that
//! repeated measurements on one long prompt can skip prefill.
//!
//! The file holds what decode reads: the sparse KV rows, the GDP state and conv
//! tail, the expert usage counters that drive placement, and the first answer
//! token.  Expert placement itself is not stored: the prompt boundary rebuilds
//! it from the counters, whatever the number of expert slots.  Nothing here
//! identifies the prefill kernels, so delete the file after changing them.

use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

use crate::gpu::{self, GpuStream};
use crate::nano_full::NanoFullModel;
use crate::nano_sparse::SPARSE_KV_CHUNK;

const MAGIC: &[u8; 8] = b"SWIKPS01";

fn io(e: std::io::Error) -> String {
    format!("prompt state: {e}")
}

fn put(w: &mut impl Write, bytes: &[u8]) -> Result<(), String> {
    w.write_all(&(bytes.len() as u64).to_le_bytes()).map_err(io)?;
    w.write_all(bytes).map_err(io)
}

/// Read one block that must be `want` bytes long, or of any sane length.
fn get(r: &mut impl Read, want: Option<usize>) -> Result<Vec<u8>, String> {
    let mut len = [0u8; 8];
    r.read_exact(&mut len).map_err(io)?;
    let len = u64::from_le_bytes(len) as usize;
    if want.is_some_and(|w| w != len) || len > 1 << 31 {
        return Err(format!("prompt state: block of {len} bytes, expected {want:?}"));
    }
    let mut out = vec![0u8; len];
    r.read_exact(&mut out).map_err(io)?;
    Ok(out)
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

impl NanoFullModel {
    /// Everything that must match between the run that saved and the one that loads.
    fn prompt_state_key(&self, prompt: &[u32], prefill_chunk: usize) -> String {
        let mut hash = 0xcbf29ce484222325u64;
        for byte in prompt.iter().flat_map(|t| t.to_le_bytes()) {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
        format!(
            "model={} prompt={}:{hash:016x} prefill_chunk={prefill_chunk} kv={:?} kv_rows_per_chunk={SPARSE_KV_CHUNK} layers={}",
            self.moe.warehouse.model_fingerprint(),
            prompt.len(),
            self.cfg.kv_format,
            self.cfg.n_layer,
        )
    }

    /// Write the state after prefilling `prompt` to `path`.
    pub fn save_prompt_state(
        &mut self,
        path: &Path,
        prompt: &[u32],
        prefill_chunk: usize,
        next_token: u32,
        stream: &GpuStream,
    ) -> Result<(), String> {
        if self.state.pos != prompt.len() {
            return Err(format!(
                "prompt state: position {} after a prompt of {} tokens",
                self.state.pos,
                prompt.len()
            ));
        }
        self.moe.wait_promotions()?;
        stream.sync()?;
        let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
        let mut w = BufWriter::new(File::create(&tmp).map_err(io)?);
        w.write_all(MAGIC).map_err(io)?;
        put(&mut w, self.prompt_state_key(prompt, prefill_chunk).as_bytes())?;
        put(&mut w, &next_token.to_le_bytes())?;
        put(&mut w, &self.moe.warehouse.export_usage())?;
        for gdp in self.state.gdp.iter().flatten() {
            put(&mut w, &f32_bytes(&gdp.read_state(stream)?))?;
            put(&mut w, &f32_bytes(&gdp.read_conv(stream)?))?;
        }
        for layer in self.state.kv.layers.iter().flatten() {
            for (addr, len) in layer.row_spans(prompt.len())? {
                let mut host = vec![0u8; len];
                gpu::memcpy_d2h_async(host.as_mut_ptr().cast(), addr as *const _, len, Some(stream))?;
                stream.sync()?;
                put(&mut w, &host)?;
            }
        }
        w.flush().map_err(io)?;
        drop(w);
        std::fs::rename(&tmp, path).map_err(io)
    }

    /// Bring a freshly loaded model to the end of `prompt` from the file at
    /// `path`, and return the first answer token.
    pub fn load_prompt_state(
        &mut self,
        path: &Path,
        prompt: &[u32],
        prefill_chunk: usize,
        stream: &GpuStream,
    ) -> Result<u32, String> {
        if self.state.pos != 0 {
            return Err("prompt state: load needs an empty sequence".into());
        }
        let mut r = BufReader::new(File::open(path).map_err(io)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(io)?;
        if &magic != MAGIC {
            return Err(format!("prompt state: {} is not a state file", path.display()));
        }
        let saved = String::from_utf8_lossy(&get(&mut r, None)?).into_owned();
        let want = self.prompt_state_key(prompt, prefill_chunk);
        if saved != want {
            return Err(format!(
                "prompt state: {} was saved for another run\n  file: {saved}\n  run:  {want}",
                path.display()
            ));
        }
        let next = get(&mut r, Some(4))?;
        let next_token = u32::from_le_bytes([next[0], next[1], next[2], next[3]]);
        let usage = get(&mut r, None)?;
        self.moe.warehouse.import_usage(&usage)?;
        for gdp in self.state.gdp.iter_mut().flatten() {
            let state = bytes_f32(&get(&mut r, Some(gdp.state.len() * 4))?);
            let conv = bytes_f32(&get(&mut r, Some(gdp.conv.len() * 4))?);
            gdp.load_state(&state, &conv, stream)?;
            stream.sync()?;
        }
        self.ensure_kv_shared(prompt.len(), stream)?;
        for layer in self.state.kv.layers.iter_mut().flatten() {
            layer.resume_at(prompt.len(), stream)?;
            for (addr, len) in layer.row_spans(prompt.len())? {
                let host = get(&mut r, Some(len))?;
                gpu::memcpy_h2d_async(addr as *mut _, host.as_ptr().cast(), len, Some(stream))?;
                stream.sync()?;
            }
        }
        if r.read(&mut [0u8]).map_err(io)? != 0 {
            return Err("prompt state: data after the last block".into());
        }
        self.state.pos = prompt.len();
        Ok(next_token)
    }
}
