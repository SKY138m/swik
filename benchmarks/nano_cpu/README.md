# Nano CPU reference harness

This directory contains the llama.cpp reference harness used to compare the
`nano_cpu` CPU reference implementation with llama.cpp for the NemoChonk /
Mistral 5 Nano model. The model weights and reference runs are not included in
this repository.

The build script targets a Linux llama.cpp shared-library build. See
[docs/windows.md](../../docs/windows.md) for the Windows status.

## Build

```sh
LLAMA_CPP_DIR=/path/to/llama.cpp \
  benchmarks/nano_cpu/build.sh
```

The build needs the shared libraries from the existing llama.cpp checkout
(`build/bin/libllama.so*`, `libggml*.so*`). `nano_ref` links only the CPU
backend; the existing `libggml.so` may still carry a GPU backend dependency,
but the harness selects the CPU device and `n_gpu_layers = 0`.

Build the swik CPU reference binary separately:

```sh
cargo build --release --bin nano_cpu
```

## Generate reference tokens and logits

```sh
benchmarks/nano_cpu/nano_ref generate \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  --prompt "The capital of France is" --n-gen 8 \
  --out-dir runs/nano_cpu/smoke

benchmarks/nano_cpu/nano_ref eval \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  --tokens-file runs/nano_cpu/smoke/tokens.json \
  --batch-size 1 --logits-out runs/nano_cpu/smoke/logits_b1.swiklog
```

`nano_ref` also supports `capture` and `capture-batch` for per-layer
intermediates and `expert-one` for a single expert. Run `nano_ref --help` for
the full option list.

The swik CPU reference reads the same `tokens.json`:

```sh
target/release/nano_cpu \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  --tokens runs/nano_cpu/smoke/tokens.json \
  --logits-out runs/nano_cpu/smoke/logits_gpu.swiklog
```

## Compare

```sh
# Five-prompt answer-token comparison between llama.cpp and nano_cpu
python3 benchmarks/nano_cpu/compare_logits.py \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf

# KL and top-1 agreement on answer positions for one or more reference dirs
python3 benchmarks/nano_cpu/eval_kl.py runs/nano_cpu/kl/ref/ko01

# Validate the smoke artifacts (tokens.json, SWIKLOG1 files, capture manifest)
python3 benchmarks/nano_cpu/check_smoke.py --smoke-dir runs/nano_cpu/smoke
```

`compare_logits.py` and `eval_kl.py` use `numpy`. `eval_kl.py` reads the prompt
ID mapping from `prompts.json`; reference directories not listed there fall
back to their directory basename. `check_smoke.py` is specific to the IQ2_S
smoke prompt used by the examples above.

## Requirements

- Linux with a llama.cpp shared-library build
- Python 3 and `numpy`
- A local NemoChonk / Mistral 5 Nano GGUF file

Generated files under `runs/` and `smoke/` are local and ignored by git. See
[THIRD_PARTY.md](../../THIRD_PARTY.md) for llama.cpp and model notices.

## Task 17: Kernel fusion and HIP graphs

Task 17's first cut found that the router was the largest GPU group, not the
expert materialization copies.  Splitting and parallelizing the router cut the
router from 12.58 to 1.95 ms/token.  Fusing the routed relu-square activation
with Q8_K quantization removed 28 launches/token and was 2.1% faster in an
unprofiled 128-token A/B.  The per-layer expert graphs are implemented and
bitwise exact, but unprofiled runs were about 1.5% slower, so they are off by
default (`--moe-graph` enables them).  Per-width draft graphs and the two-stage
output read were not completed; their measured cost and reasons are below.
FFI calls fall from 1,265 to 873 with graphs, but that only lowers CPU-side
call overhead: the graph still dispatches the same 15 kernels per layer and
adds D2D copies, so GPU kernel count and GPU time do not fall.  Net actual
dispatches remain 1,265 throughout; the router split adds 28 and the
activation fusion removes 28.

### Measurement method and limits

`--gpu-profile` records HIP event spans around decode groups and counts
successful FFI kernel launches in `gpu::check_hip`.  The ROCm kernel profiler
(`rocprofv3`) is not installed on this PC, so this is not a per-kernel DRAM
counter trace.  Groups contain the kernels listed under `Implementation`;
`ffi_calls_total` counts successful FFI kernel-wrapper calls.  In the
non-graph path each wrapper launches one kernel, so FFI calls equal GPU
dispatches; in the graph path one `graph_launch` call dispatches a layer's
nodes and the D2D copies are not counted.  Event
spans are GPU-only and exclude host waits; the profile adds one end-of-token
stream sync, so its wall time is not used for speed comparisons.  The group
table uses the final default build (fused activation, no graph) on the
`NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` model, RX 9070, 5,000
expert slots, fresh default counts, the 32-token English prompt and 24
generated tokens; the profiler starts after 8 tokens.
The 1,265 actual dispatch count below is derived from the wrapper structure
(one kernel per non-graph wrapper; 15 captured nodes per graph), not from a
hardware counter, because no kernel profiler is available on this PC.

Weight bytes are derived from the GGUF tensor table (`block_size` and
`type_size_bytes` in `src/gguf.rs`) and count only weights read by the group.
Activations, KV cache and GDP state are additional traffic.  Effective GB/s is
`weight bytes / event time` and is therefore a lower bound on real memory
traffic, not a claim about DRAM utilization.  The model has 28 MoE layers
(all width 4,096), 32 GDP layers, 8 sparse-attention layers and 4 dense FFN
layers; all 28 MoE layers share dimensions but not weight formats (15
up/down format combinations), so a graph must be per layer.

### Final default group table

| Group | ms/token | weight MB/token | effective GB/s | event spans/token |
| --- | ---: | ---: | ---: | ---: |
| `gdp_attention` | 5.390 | 854.440 | 158.5 | 32 |
| `moe_expert_up` | 3.329 | 310.395 | 93.2 | 28 |
| `moe_expert_down` | 2.354 | 273.777 | 116.3 | 28 |
| `moe_shared_expert` | 1.597 | 320.078 | 200.4 | 28 |
| `router_logits` | 1.459 | 176.161 | 120.7 | 28 |
| `sparse_attention` | 1.331 | 270.926 | 203.6 | 8 |
| `head_logits` | 1.311 | 427.819 | 326.3 | 1 |
| `dense_ffn` | 0.914 | 320.864 | 351.1 | 4 |
| `moe_combine_norm_up` | 0.833 | 70.189 | 84.3 | 28 |
| `moe_latent_down` | 0.637 | 70.189 | 110.2 | 28 |
| `read_attn` | 0.574 | - | - | 40 |
| `router_topk` | 0.495 | 0.172 | 0.3 | 28 |
| `read_ffn` | 0.459 | - | - | 32 |
| `read_shortcut` | 0.398 | - | - | 28 |
| `write_ffn` | 0.287 | - | - | 32 |
| `moe_add` | 0.227 | - | - | 28 |
| `head_norm` | 0.015 | - | - | 1 |

The listed groups total 21.609 ms/token of GPU event time.  The weight groups
account for 3.095 GB/token, or about 143 GB/s across the whole table; the
largest time sinks (`gdp_attention`, expert up/down, shared expert) are far
below 520 GB/s.  This table is the starting point for the follow-up
bandwidth work.  Total FFI launches are 1,265/token.  The largest launch counts
are:

| Kernel | launches/token |
| --- | ---: |
| `matmul_quant_q8_1_batch_consistent_f32` | 385 |
| `quantize_q8_1_f32` | 193 |
| `nano_read_streams_f32` | 101 |
| `rms_norm_f32_inplace` | 101 |
| `nano_write_streams_f32` | 72 |
| `nano_moe_expert_dot_f32` | 56 |
| `nano_gdp_apply_f32` / `post` / `prep` | 32 each |
| `nano_relu_sqr_q8_1_f32` | 32 |
| `nano_moe_router_logits_f32` / `topk` | 28 each |
| `nano_moe_quantize_q8k_f32` / `relu_sqr_q8k` | 28 each |

The router is now 1.95 ms of the 21.61 ms; the baseline before Task 17 had the
same 1,265 launches and 31.415 ms of GPU groups, with `moe_router` at
12.577 ms/token.

### Router

The original router was one 512-thread block (one thread per expert) with a
serial top-10 scan on thread 0.  A transposed gate layout made it slower
(`moe_router` 12.577 -> 16.448 ms/token), probably because each thread lost
its sequential row stream; that experiment was reverted.

The final router has two kernels:

- `nano_moe_router_logits_kernel`: one thread per expert, 64 threads/block,
  vector loads with the exact original `j=0..n_embd-1` `__fadd_rn` order.
- `nano_moe_router_topk_kernel`: a 512-thread shared-memory argmax reduction
  per selected slot, with the same higher-score/lower-id tie rule.  The
  top-k scan fell from 10.367 to 0.485 ms/token.

`nano_moe_check router` compares the split router against the old router and
the CPU captures on all 224 `(prompt, layer)` cases: top-k mismatches 0, and
split-router bitwise logits/probabilities/top-k mismatches 0.  The remaining
224 weight bit mismatches are the pre-existing CPU-vs-GPU sigmoid rounding
(max abs 2.384e-7, relative 1.631e-6); top-k ids and order pass.  The split
adds 28 launches/token; the activation fusion below removes 28, so the net
launch count stays 1,265.  An unprofiled 128-token router A/B (warmup, fresh
counts, three alternating pairs; old vs split, both with fused activation and
no graph) measured 4.660/4.683/4.694 s for the old router and
3.341/3.357/3.335 s for the split router, i.e. 36.45 vs 26.18 ms/token
(about 28% faster).  The split's win is wall time and GPU group time; it adds
28 actual kernel dispatches, which the fusion removes, so the actual kernel
dispatch count remains the baseline 1,265.

### Activation and normalization fusion

`nano_moe_relu_sqr_q8k_f32` fuses routed `relu_sqr` and Q8_K quantization into
one kernel.  It uses one 256-thread block per 256-element Q8_K block and a
shared-memory maximum-abs reduction whose lower-index tie break matches the
serial scan; output bytes are bitwise identical to the two-kernel path.  A
64-token `eval-tokens` logits file was byte-for-byte identical before and after
the fusion.  In an unprofiled 128-token A/B with warmup and fresh counts
(three alternating pairs, graph off):

| Pair | fused (s) | separate (s) |
| --- | ---: | ---: |
| 1 | 3.355 | 3.403 |
| 2 | 3.345 | 3.480 |
| 3 | 3.362 | 3.398 |

Means are 26.20 vs 26.77 ms/token (about 2.1% faster), and `moe_expert_up`
drops from 3.664 to 3.329 ms/token.  The sample is only three pairs and the
difference is small, so this is better treated as a no-loss cleanup than as a
proven 2% speedup.  Fusion is kept on by default because it was faster in
every pair and removes a launch per MoE layer.

The existing fused read-streams+RMSNorm path was also tested: it is bitwise
identical and removes 101 launches/token, but the read groups grow from about
1.42 to 2.26 ms/token on this GPU.  It was reverted to the unfused path.

### Per-layer expert graphs

`--moe-graph` captures one HIP graph per MoE layer after the router round-trip
and the warehouse residency step.  Capture contains no allocation, host wait,
D2H copy or expert copy: it records the latent down projection, Q8_K
quantization, both expert dot products, combine, routed RMSNorm, latent up
projection, shared expert and residual add.  Expert addresses are read through
the warehouse's per-layer device table on every replay, so loading, evicting
or moving an expert does not rebuild a graph.  Each replay copies the two
per-token inputs into persistent buffers, launches the graph, and copies the
persistent output to the caller's buffer.

The graph is bitwise identical (64-token `eval-tokens` logits file matches the
no-graph file).  `ffi_calls_total` drops from 1,265 to 873/token, but actual
kernel dispatches do not: each graph replay still dispatches the 15 layer
kernels from one call, so the total stays 1,265 kernels/token and the graph
adds 84 D2D copies/token.  The 28 graph launches replace 420 individual
kernel-wrapper calls; the copies are not counted in `ffi_calls_total`.  In
unprofiled 128-token A/B runs (warmup, fresh counts, graph first in each
pair):

| Pair | graph (s) | no graph (s) |
| --- | ---: | ---: |
| 1 | 3.387 | 3.362 |
| 2 | 3.388 | 3.355 |
| 3 | 3.385 | 3.335 |
| 4 | 3.408 | 3.320 |
| 5 | 3.395 | 3.334 |

The graph build is about 1.5% slower in that order despite fewer launches.
An order-reversed rerun with the same final binary (no-graph then graph, three
pairs) measured 3.356/3.385/3.327 s for no-graph and 3.366/3.358/3.362 s for
graph, so the graph was still not faster (about 0.2% slower within noise).
GPU event time is essentially unchanged (the graph's `moe_graph` span is about
9.0 ms/token), and the extra input/output D2D copies and graph replay overhead
offset the launch savings.  It is therefore off by default and kept behind
`--moe-graph` for reference.  `init_expert_graphs` refuses a configured
overlap runtime or CPU expert path, and `generate --moe-graph` is rejected
with MTP drafting, because the MTP/draft paths use their own expert tables.
Per-width draft graphs were not implemented: the current MTP
cap is width 3 (Task 16), widths 2-4 would need the batch MTP verification
path, and MTP was slower than ordinary decode at every width.  Width-1
ordinary decode is covered by the per-layer graphs above.

### 100% VRAM-hit upper bound

`eval-tokens --force-resident` is the diagnostic upper bound.  After the
router's top-k D2H, any selected expert that is not in VRAM is replaced by a
distinct resident expert of that layer; the ids are copied back to the device,
and the residency/copy/CPU path is skipped.  It deliberately produces
different answers and does not save counts.  With `--warmup`, both the
measured placement and the measured warehouse stats come from the measured
pass.

On the first 256 tokens of the English 2,048-token baseline, the actual run
had 64,764 VRAM hits out of 71,680 selected slots (90.35%), 6,916 loads,
12.584 GiB of H2D expert traffic, no SSD reads and no RAM evictions.  The
upper-bound run replaced 4,738/71,680 slots, made zero ensure calls, zero
expert copies and zero SSD reads.  Across three 256-token runs (system load
varied), actual took 7.638/7.646/9.054 s (29.84/29.87/35.37 ms/token; median
29.87) and the upper bound took 6.783/7.339/6.777 s
(26.50/28.67/26.47 ms/token; median 26.50), a median difference of
3.37 ms/token (11.3%).  GPU event groups were 19.7-20.1 ms in the two clean
pairs and 23.1 ms in the loaded actual run; in the clean pairs they are equal
within noise, so the gain is in host wait for expert copies, not in GPU
kernels.  One upper-bound run reported 6,710 RAM evictions and six trimmed
chunks from the post-layer `apply_memory_pressure` path, which still runs and
only releases host RAM; the clean rerun reported 0 evictions and still had
`ensure_calls=0`, `h2d=0` and `ssd_reads=0`.  Those evictions are host RAM
pressure handling, not expert copies.  The clean upper-bound rerun (no RAM
evictions) was 6.777 s, or 26.47 ms/token.  The 90.35% rate is measured after a
`--warmup` pass over the same token sequence, not a cold-start rate.  The
force-resident replacement also picks the lowest-id resident experts
deterministically, so its 6.6% replaced slots may be more cache-friendly than
real misses; it was not randomized.

### Deferred work

- **Output two-stage read (Task 17 item 5):** `head_logits` is 1.311 ms/token
  and 427.8 MB of weights (326 GB/s effective).  The conditional test would
  spend about 100 expert slots on a 2-bit copy and need a per-block error
  certificate; the expected 3-4% GPU-time gain is not established.  This is
  left for Task 28's output-layer work, which has the same requirement.
- **Per-width draft graphs (Task 17 item 4):** see the graph section above.
- **Further graph copy removal or multi-stream graphs:** not attempted because
  the single-stream result was already negative and `docs/speed.md` records a
  48% regression for multi-stream graphs.
- **Next bottleneck after Task 17 (Task 20):** 3.095 GB/token of weights at
  520 GB/s would be 5.95 ms.  The 256-token actual wall is about 29.8 ms/token
  while GPU groups are about 20 ms, so roughly 10 ms/token is host-side wait,
  dominated by the per-layer router D2H sync.  Task 20 starts there rather
  than with more launch-count reduction.

### Files and checks

New: `src/nano_profile.rs`.  Changed: `hip/nano_moe.hip` (split router,
parallel top-k, fused relu-square+Q8_K), `hip/kernels.h`, `src/gpu/ffi.rs`,
`src/gpu/mod.rs`, `src/nano_moe.rs` (router scratch, fusion call sites,
force-resident expert replacement, graph capture/replay, graph scratch),
`src/warehouse.rs` (`replace_misses_with_resident`, `reset_stats`),
`src/nano_full.rs` (on-demand graph enable), `src/bin/nano_moe_check.rs`
(split-router bitwise check), `src/bin/nano_run.rs` (`--gpu-profile`,
`--force-resident`, `--moe-graph`, usage/help) and `src/lib.rs`.

Final checks:

- `cargo test --release`: 109 passed, 2 ignored, 0 failed.
- `cargo test --release --no-default-features --lib`: 74 passed, 0 failed.
- `nano_moe_check router`: all 224 capture cases and both synthetic tie cases
  pass; split-router bit mismatches 0.
- `nano_moe_check fusion`: mixed-sign, zero, positive-tie, all-nonpositive and
  saturation cases; 1,560 bytes compared, 0 mismatches.  (A negative signed
  maximum cannot occur after relu-square; the negative-input blocks test the
  zero path.)
- `nano_moe_check layer`: completes with the same CPU-vs-capture result as
  Task 16 (worst relL2 2.889e-2 at layer 25; the GPU path is not bitwise to
  this CPU capture).
- `nano_mtp_check verify --tokens .../t16_parity_en_base/tokens.json`: four
  batch rows and hidden rows bitwise equal, zero argmax mismatches,
  after-commit next token 3236 matches.
- Generated 64-token and 128-token answers match the Task 16 baselines; the
  64-token eval logits file is byte-for-byte identical across fusion and
  graph builds.
- `git diff --check`: clean.

### Completion criteria

| Criterion | Result |
| --- | --- |
| Answers bitwise equal at each stage | **Met:** split-router logits/probabilities/top-k are bitwise equal to the old router on all 224 capture cases; fused relu-square+Q8_K is byte-for-byte equal to the separate kernels (`nano_moe_check fusion`: 1,560 bytes, 0 mismatches, plus the 64-token logits file); graph replay is bitwise equal to the no-graph path (64-token logits file); generated 64/128-token answers match the Task 16 baselines. |
| Launch/FFI count and GPU time per token before/after | **Provided, with both counts:** baseline and final default both execute 1,265 actual kernel dispatches and 1,265 FFI calls; GPU groups fall 31.415 -> 21.609 ms (router 12.577 -> 1.954 ms).  The router split adds 28 dispatches and fusion removes 28, so the net actual dispatch count is unchanged.  Graph opt-in reduces FFI calls to 873 but still dispatches 1,265 kernels plus 84 D2D copies and is about 1.5% slower unprofiled, so it is off by default. |
| Difference between 100% hit upper bound and actual | **Provided:** actual 90.35% VRAM hits (64,764/71,680); upper bound skipped all expert copies (4,738 replacements); three 256-token runs gave actual median 29.87 ms/token and upper median 26.50 ms/token (3.37 ms/token, 11.3% difference); clean-pair GPU groups are unchanged within noise, so the gain is host copy wait. |
| Fuse adjacent small kernels; report what helped | **Provided:** routed relu-square+Q8_K kept (bitwise; faster in all three A/B pairs, 2.1% mean, treated as a no-loss cleanup); read+RMSNorm bitwise but slower (reverted); transposed router slower (reverted); router+top-k was split into two parallel kernels because the fused single-block version was the largest bottleneck. |
| HIP graph per block; address table means no rebuild on placement changes | **Implemented but off by default:** one graph per MoE layer, captured after residency; table addresses are read on each replay; bitwise-identical; launch count 873; unprofiled result slightly slower. |
| Per-width draft graphs and output two-stage read | **Not completed:** documented above; left for Task 28 / the batch-verification work. |
