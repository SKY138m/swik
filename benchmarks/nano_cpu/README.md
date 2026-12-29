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

## Single-token decode speed

### Result

The single-token GPU path got substantially faster, but the 100 tok/s target
was not reached.  With 5,767 VRAM expert slots (the maximum that fits beside
the loaded weights on the RX 9070), a 256-token English replay dropped from
6.259 s to 4.096 s (24.45 to 16.00 ms/token, 40.9 to 62.5 tok/s).  The
100% VRAM-hit diagnostic dropped from 5.533 s to 3.348 s (21.61 to 13.08
ms/token, 46.3 to 76.5 tok/s).  In 1,000-token Korean/English/code
generations the new path measured 48.5/46.3/36.9 tok/s, still far below 100.

### What changed

- **Router overlap.**  In the GPU-only path the router logits, top-k and
  pinned D2H copy now run on a side stream that waits only for the shortcut
  read, while attention runs on the compute stream.  The host waits for the
  router event only inside the MoE layer.  The old serialized router plus
  host round-trip is removed from the critical path; this alone took about
  8% off a 5,000-slot 256-token run in an A/B with the other changes fixed.
- **Expert residency fast path.**  When all selected experts are already in
  VRAM, `ensure_experts_impl` returns before allocating victim-protection
  sets or synchronizing.  When a miss is repaired from pinned RAM, the GPU
  copies and table updates stay queued on the compute stream ahead of the
  expert kernels, so the host no longer blocks on attention.  The stream is
  still synchronized whenever a pageable staging copy was used.
- **Warp-cooperative expert GEMV.**  One warp now handles one routed-expert
  row instead of one thread handling a whole row.  Lanes cover the Q8_K
  block layout, integer lane sums are reduced by warp shuffles, and lane 0
  keeps the exact per-block float scaling and accumulation order.  All six
  expert formats use the same templated kernel.  The 8-byte integer dot uses
  two RDNA4 `sdot4` instructions; the integer sum is exact and
  `nano_moe_check experts` is bitwise equal to CPU on 408,576 outputs
  (0.19 s).
- **Standalone rounding.**  The HIP compiler contracted the block multiply
  and add into an FMA and changed the last bit.  The block multiply now uses
  an explicit `v_mul_f32` on gfx1200/gfx1201, with the scalar helper as the
  fallback.  This restored bitwise parity with the CPU Q8_K rule.
- **MT=1 matmul specialization.**  The batch-consistent Q8_1 matmul now
  dispatches a dedicated `MT=1` instantiation when `m == 1`, keeping the same
  arithmetic and accumulation order while removing seven predicated-off
  token iterations.
- **Host work removed.**  `apply_memory_pressure` moved from every MoE layer
  to the token boundary.  The profiler reuses one event pair per span and
  can record only top-level spans; nested GDP/MoE spans give a breakdown
  without changing normal runs.
- **Maximum slots.**  The benchmark also reports the maximum-fit 5,767 slots
  (11.205 GiB, 0.926 GiB free) instead of 5,000.  The VRAM-hit rate rises
  from 90.35% to 92.90%, but answers are unchanged.

Rejected experiments:

- A dedicated copy stream with an event wait for expert H2D copies made the
  256-token run 5.02 -> 5.69 s (about 13% slower).  It was removed.
- A one-warp-per-expert router logits kernel that folded tiles on lane 0 was
  slower than the existing 64-thread vector-load kernel; the existing kernel
  was kept.
- Routing the Q8_1 matmul through the existing one-row GEMV kernel changed
  generated tokens, so that experiment was removed rather than shipped.
- The existing fused read-streams+RMSNorm path and per-layer HIP expert
  graphs remain as documented in the preceding kernel-fusion section
  (slower/off by default).

### Measurement method

All timings use the NemoChonk Nano model on the RX 9070 with 256-token
`eval-tokens` replays, `--warmup`, fresh counts and `--no-warm-start`, unless
stated otherwise.  The English 256-token sequence is the one used for the
earlier upper-bound measurements.  The old binary is the previous final
build; the new binary is the commit carrying this section.  At 5,000 slots
the actual medians use three old and three new runs; at 5,767 slots they use
two old and six new runs; the 100%-hit (`--force-resident`) medians use two
old and three new runs.

The time tables come from `--gpu-profile`.  A profile event pair adds host
time and GPU idle bubbles, so the profile wall is larger than an unprofiled
run.  The top-level table uses
`SWIK_NANO_PROFILE_TOP_ONLY=1` (depth-1 spans only).  The table below reports
the raw profile wall so that every measured span and the out-of-span host
gap sum to that wall.  The separate unprofiled wall and the profile overhead
are shown below the table; the overhead is not subtracted from individual
rows because per-span event-record cost is not known exactly.  This is a
wall-time attribution, not a hardware DRAM counter trace; `rocprofv3` is not
installed on this PC.

### 256-token A/B

| Case | Old | New | Throughput change |
| --- | ---: | ---: | ---: |
| 5,000 slots, actual (90.35% hits) | 6.624 s, 25.88 ms/token, 38.65 tok/s | 4.406 s, 17.21 ms/token, 58.10 tok/s | +50.3% |
| 5,767 slots, actual (92.90% hits) | 6.259 s, 24.45 ms/token, 40.90 tok/s | 4.096 s, 16.00 ms/token, 62.51 tok/s | +52.8% |
| 5,767 slots, 100% hit (`--force-resident`) | 5.533 s, 21.61 ms/token, 46.27 tok/s | 3.348 s, 13.08 ms/token, 76.46 tok/s | +65.2% |

At 5,000/5,767 slots the new path loads 49.2/36.7 MB/token of experts from
pinned RAM (12.584/9.183 GiB over 256 tokens).  Both cases had zero SSD
reads, zero RAM evictions and identical VRAM-hit counts in the old and new
builds because the placement policy was unchanged.

### One-token time table, before and after

Both columns use the same 256-token replay and 5,767 slots, actual (not
force-resident) runs.  The old column was measured with the old binary's
profile (402 spans/token); the new column uses top-only spans (374
spans/token, including 28 `router_prefetch` launch spans on the compute
stream).  The table reports the raw profile wall: every measured span and
the profiler's out-of-span host gap are included, so the shares sum to 100%
of that profile wall.  Profiler event overhead is therefore inside the
span rows and is not separately subtracted.

| Component | Old profile ms | Old share | New profile ms | New share |
| --- | ---: | ---: | ---: | ---: |
| GDP attention | 4.849 | 17.2% | 3.764 | 19.7% |
| Routed expert up + down | 5.308 | 18.9% | 3.099 | 16.2% |
| Sparse attention | 1.294 | 4.6% | 1.112 | 5.8% |
| Shared expert | 1.443 | 5.1% | 1.090 | 5.7% |
| Router logits + top-k | 1.795 | 6.4% | side stream, overlapped | - |
| Head logits | 0.863 | 3.1% | 0.644 | 3.4% |
| Dense FFN | 0.788 | 2.8% | 0.583 | 3.1% |
| Combine + norm + latent up | 0.764 | 2.7% | 0.685 | 3.6% |
| Latent down | 0.595 | 2.1% | 0.486 | 2.5% |
| Reads, writes, adds, head norm, router launch | 1.911 | 6.8% | 2.137 | 11.2% |
| Out-of-span host gap | 8.510 | 30.3% | 5.496 | 28.8% |
| **Profile wall total** | **28.120** | **100%** | **19.096** | **100%** |

The unprofiled wall is smaller because the profiler adds event-record cost.
The difference is the profiler overhead, not a change in the measured work.

| Wall | Old | New |
| --- | ---: | ---: |
| Profile wall (top-level spans + host gap) | 28.120 ms | 19.097 ms |
| Unprofiled wall | 24.447 ms | 15.969 ms |
| Profiler event overhead (included in profile wall) | 3.673 ms | 3.128 ms |
| 100%-hit unprofiled wall | 21.611 ms | 13.078 ms |

The new out-of-span host row is 5.496 ms.  Of that, 2.798 ms is the
out-of-span gap measured in the 100%-hit run, and 2.698 ms is the extra
expert H2D and table-update work between spans in the actual run.  The
profile's host notes show `ensure_experts` 0.224 ms/token and
`router_event_wait` 14.039 ms/token; both waits are overlapped with GPU work
and are not added to the wall.  The remaining 2.798 ms 100%-hit gap covers
kernel submission gaps, token-boundary synchronization and profiler
boundary cost.

The new router moves 1.795 ms of old profile work off the main critical
path.  The full nested profile shows 1.526 ms of `router_logits` plus
0.732 ms of `router_topk` on the side stream, with event overhead included.
The largest remaining items are GDP attention and the routed experts; both
are bandwidth- and dequantization-bound.

### 1,000-token generations

The three prompt files are `ko-r-11`, `en-r-11` and `code-r-11`; each run
used `--ignore-eos --n-gen 1000`, 5,767 slots, a fresh counts file with the
default counts as warm-start priors, and no MTP (drafting was excluded by
the request).  Old and new generated token sequences are
identical for all three languages (1,041/1,032/1,036 tokens including the
prompt).

| Language | Old decode | Old tok/s | New decode | New tok/s | New hit rate | SSD read |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Korean | 29.810 s | 33.51 | 20.581 s | 48.54 | 92.76% | 29.565 GiB |
| English | 32.085 s | 31.14 | 21.602 s | 46.25 | 92.29% | 29.813 GiB |
| Code | 36.084 s | 27.69 | 27.072 s | 36.90 | 89.27% | 32.307 GiB |

New decode times are means of two runs (999 decode steps each); the old
times are one run each at the same settings.  The long runs are much slower
than the 256-token replay because RAM (15.1 GiB) plus VRAM cannot hold the
full expert working set.  The code run read 32.3 GiB from SSD over 1,000
tokens and had 35,911 RAM evictions; Korean and English were similar.  A
code run with `--replace lru` measured 27.005 s, 36.99 tok/s, 88.91% hits
and 33.664 GiB of SSD reads, so LRU is not a material improvement and the
default score policy was kept.  The engine records SSD bytes but has no
per-token SSD service-time counter.  The code run's 27.1 ms/token is 11.1
ms/token above the 256-token replay; the 32.3 GiB of SSD reads, 35,911 RAM
evictions and the copy/table updates are the observed churn, but their
individual time split was not isolated.

### Answers and checks

- 64-token greedy English generation is token-for-token and text-identical
  to the previous binary at both 5,000 and 5,767 slots.
- The three 1,000-token generations above are token-for-token identical to
  the pre-change binary.
- `nano_moe_check experts`: PASS, 408,576 f32 outputs bitwise equal to CPU,
  0 mismatches in 0.19 s.
- `nano_moe_check router`: PASS, 224 capture cases, 0 top-k mismatches, 0
  split-router bit mismatches; the pre-existing 224 CPU-vs-GPU weight
  rounding cases remain (max |dw| 2.384e-7, relative 1.631e-6).
- `cargo test --release`: 109 passed, 2 ignored, 0 failed.
- `cargo test --release --no-default-features --lib`: 74 passed, 0 failed.
- `git diff --check`: clean.

### Limits and the 100 tok/s blocker

The measured 100% VRAM-hit result is 76.5 tok/s at 5,767 slots and
13.08 ms/token.  This is not a hard hardware upper bound: the same
100%-hit schedule still has a 2.80 ms out-of-span host gap and 1,264 kernel
calls per token, so some of the 3.1 ms/token needed to reach 10.0 ms is
still addressable by launch/fusion work.  It is the measured limit of the
current kernels and host schedule, not a proof that 100 tok/s is impossible.
The largest 100%-hit items are GDP attention 3.55 ms, routed experts
2.61 ms, sparse attention 1.06 ms, the shared expert 0.84 ms, head logits
0.63 ms, dense FFN 0.55 ms and host gaps 2.80 ms.  The GPU groups are
dominated by quantized weight reads and dequantization; with no hardware
DRAM counter on this PC they are not proven to be at the memory limit.
Further gains would need kernel fusion or graph capture across whole layer
blocks, or a lower-bit repack with fewer LUT operations; neither was
completed here.

Actual conversations do not reach the 13.08 ms 100%-hit result either,
because the expert working set exceeds RAM + VRAM.  At 5,767 slots the
256-token run has
92.90% hits and 36.7 MB/token of RAM-to-VRAM copies (about 2.70 ms/token).
Over 1,000 tokens the cache churns: the three languages measured
89.27-92.76% hits, 19k-36k RAM evictions and 29.6-32.3 GiB of SSD reads,
falling to 36.9-48.5 tok/s.  The simulator's score rule includes a two-miss
candidate filter, 1.25x admission margin and a move budget that the engine
does not implement; adding those, or enlarging the cache, is the next
policy/memory work rather than a kernel-speed win.  MTP drafting and
multi-token verification were explicitly out of scope for this measurement, so
the table has no draft-on column.

### Files and checks

Changed: `hip/nano_moe.hip` (warp expert GEMV, sdot4, standalone rounding,
router kernel retained), `hip/quant_matmul.hip` (MT=1 instantiation),
`src/nano_moe.rs` (router side-stream prefetch, no-sync residency, memory
pressure at the token boundary), `src/warehouse.rs` (all-hit fast path and
no-sync ensure), `src/nano_full.rs` (router prefetch launch),
`src/nano_gdp.rs` (nested GDP spans) and `src/nano_profile.rs` (pooled
events, nested/top-only spans, host notes).

### Completion criteria

| Criterion | Result |
| --- | --- |
| Korean, English and code conversations average 100 tok/s over 1,000+ tokens; report draft on and off | **Not met:** new path measured 48.54/46.25/36.90 tok/s (old 33.51/31.14/27.69); 256-token actual 62.51 tok/s and 100%-hit result 76.46 tok/s.  Drafting was excluded by instruction, so only draft-off values exist. |
| One-token time table before and after; sum explains at least 95% of total | **Met:** before/after raw profile tables sum to 28.120/19.097 ms/token (100% of profile wall); unprofiled walls are 24.447/15.969 ms and the 100%-hit post-change wall is 13.078 ms. |
| Answers are the same | **Met:** 408,576 expert outputs bitwise equal; router protocol passes; 64-token and 1,000-token Korean/English/code generations token-for-token equal to the old binary. |
| If short of 100 tok/s, report the blocker and upper bound | **Met:** current 100%-hit schedule measures 76.5 tok/s at 13.08 ms/token and is not a hard hardware bound; main items and the long-run RAM/SSD churn are quantified above. |

## Sharing spare KV chunks with experts

### Result

`--share-kv` reserves the maximum-context sparse KV cache as 40 MiB chunks
and lends every unused chunk to expert storage.  With 5,000 requested expert
slots and a 262,144-token context, 64 chunks (2.500 GiB) are reserved and all
64 are lent at the start: 3,719 base slots plus 1,281 borrowed slots.  During a
260,115-token conversation the chunks were converted one by one to KV and the
expert count fell from 5,000 at zero context to 4,984 after the first chunk
and 3,719 at the end.  The largest switch pause in that run was 5.174 ms
(median 3.573 ms), while one decode step at the same context took 100.1 ms.
The prompt ran at 565.1 tok/s overall and 15 single-token decode steps after
it measured 10.0 tok/s.  Enabling `--share-kv` therefore reduces the base
expert slots when the KV reserve grows (3,719 base for 5,000 requested slots
at 262K), while the unused KV chunks are lent to experts at short context.

The feature is opt-in.  Without `--share-kv` the engine keeps the lazy KV
allocation and per-layer expert slot pools.  The shared path cannot be
combined with `--cpu-experts` or `--mtp-model`.

### How the shared arena works

- At model build the warehouse allocates `ceil(max_tokens / 4,096)` chunks.
  For the Nano layout each 40 MiB chunk holds one 4,096-token slab for each
  of the eight sparse layers: K 2 MiB, V 2 MiB and indexer K 1 MiB, or 5 MiB
  per layer.  The same 40 MiB chunks can instead hold expert up/down pairs.
- `--expert-slots N` remains the desired **zero-context** expert count.  Up to
  the number of chunks that fit under N while leaving `n_expert_used` base
  slots per MoE layer are lent to the layers round-robin; the remaining base
  slots are split evenly.  With N=5,000 and a 262,144-token context the
  startup log reports 64 reserved chunks, 3,719 base slots, 64 lent chunks
  and 5,000 total slots.  The VRAM check subtracts all reserved KV chunks
  before sizing the base slots and only reduces base slots when VRAM is
  short, so the reserved KV space always remains available for the maximum
  context.
- A chunk is `Free`, owned by one expert layer, or owned by the KV cache.
  An expert-owned chunk keeps its slot range when it becomes KV and gets the
  same range back when the conversation ends.  Each layer has a simple slot
  address table; no HIP virtual memory or address stitching is used.
- When a new 4,096-token KV chunk is needed, `acquire_kv_chunk` uses a free
  chunk first.  Otherwise it picks the expert-owned chunk with the lowest sum
  of the warehouse's per-expert policy scores (the decayed use score divided
  by expert bytes, the same score used for normal VRAM replacement), with
  occupancy and chunk index as tie breakers.  Empty chunks have score zero.
- Before eviction the compute stream is drained.  Every resident expert in
  the chosen chunk is copied to RAM if RAM can make room; otherwise that
  expert is discarded.  Its address-table entry is cleared, the slots are
  removed from the layer, and the stream is drained again before the KV
  kernels may overwrite the chunk.  The switch pause includes the drain, the
  RAM D2H copies and the table update.
- At the start of a new conversation, `reset_state` returns every KV chunk to
  its expert layer (or to the free list if it was never lent), then fills
  only the newly free slots with the highest-score non-resident experts of
  each layer in score order.  It does not evict already resident experts.
- The sparse caches have an external mode that installs the three per-layer
  addresses of a shared chunk into their existing address tables.  The
  attention and indexer kernels are unchanged.  MTP draft caches and the
  normal `--share-kv`-off path keep their allocated chunk storage.

### Measurement method

All runs used the NemoChonk Nano model on the RX 9070 with default expert
counts as warm-start priors, a fresh counts file, no MTP, no CPU experts and
no expert graphs.  A `--share-kv` switch pause is measured around
`acquire_kv_chunk` plus table installation; it includes the stream drain and
RAM D2H copies but not the next token's kernels.  The interval tok/s in the
log is the number of tokens between chunk switches divided by the elapsed
time; during prompt batches it is prompt-processing throughput, and during
single-token replay it is decode throughput.

### Four-thousand-token boundary, single-token replay

A 4,352-token synthetic replay at 5,000 slots with a 16,384-token context
reserve installed its first chunk at position 1 and its second at position
4,097.  Expert slots fell 5,000 -> 4,983 -> 4,959, the cumulative VRAM hit
rate at the second switch was 93.26%, and the two switch pauses were 0.242 ms
and 3.006 ms.  The replay took 96.163 s (22.09 ms/token, 45.3 tok/s).

### Sixteen-thousand-token prefill, sharing on and off

The same 16,384-token synthetic prompt was prefilled in 4,096-token batches
with and without sharing:

| Measurement | `--share-kv` | Off |
| --- | ---: | ---: |
| Prompt time | 30.294 s | 30.095 s |
| Prompt throughput | 540.8 tok/s | 544.4 tok/s |
| Next token | 1034 | 1034 |

The shared run installed chunks at contexts 4,096, 8,192, 12,288 and 16,384.
Its expert count fell 4,983 -> 4,959 -> 4,932 -> 4,909, the cumulative prompt
hit rate was 23.4-25.2% after the first switch, the interval prompt throughput
was 437.8 / 571.7 / 597.7 tok/s, and the pauses were 0.238 / 3.061 / 3.313 /
3.266 ms.

### 5,115-token prompt and 32 generated tokens, sharing on and off

An English prompt of 5,115 tokens was prefilled in 1,024-token batches and
decoded for 32 greedy tokens.  The share and off runs produced identical
5,147-token sequences and identical generated text.

| Measurement | `--share-kv` | Off |
| --- | ---: | ---: |
| Prompt time | 13.318 s | 13.341 s |
| Prompt-boundary replan | 5.238 s | 5.246 s |
| 31 decode steps | 2.191 s | 2.150 s |
| Decode per step | 70.68 ms | 69.35 ms |
| Decode throughput | 14.15 tok/s | 14.42 tok/s |

The shared run installed chunk 0 at the first 1,024-token batch boundary
(0.211 ms pause, 5,000 -> 4,983 slots) and chunk 1 at the final part of the
prompt (context 5,115, 3.483 ms pause, 4,960 slots).  The cumulative hit rate
at that switch was 49.55% and the interval prompt throughput was 370.11 tok/s.

### 4K to 262K in one conversation

A 260,115-token prompt with a 262,144-token context reserve ran as one
conversation at 5,000 slots, followed by 16 greedy tokens.  All 64 KV chunks
were installed during the prompt.  The full log gave:

| Context | Expert slots after both chunks | Cumulative hit rate | Interval prompt tok/s | Switch pauses |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 4,928 | 25.85% | 519.75 | 3.966 / 3.552 ms |
| 32,768 | 4,859 | 23.39% | 633.62 | 4.327 / 0.405 ms |
| 65,536 | 4,714 | 23.13% | 603.71 | 3.761 / 3.960 ms |
| 131,072 | 4,418 | 20.74% | 546.88 | 3.652 / 3.330 ms |
| 196,608 | 4,088 | 21.21% | 553.92 | 3.689 / 3.456 ms |
| 253,952 | 3,766 | 22.21% | 545.42 | 3.703 / 3.603 ms |
| 260,115 | 3,719 | 22.44% | 409.16 | 3.812 / 3.578 ms |

The first two chunks were installed at the 8,192-token batch boundary
(5,000 -> 4,984 -> 4,968 slots, pauses 0.272 and 0.263 ms); there are no
lookups before the first prompt batch, so the 8,192 row has a 0% hit rate and
is omitted from the table.  Across all 64 switches the pause was 0.263 ms
minimum, 3.573 ms median and 5.174 ms maximum.  The final context's 409.16
tok/s is the partial last 6,163-token batch; the other intervals range from
519.75 to 633.62 tok/s.  Over the whole prompt the rate was 565.1 tok/s
(460.292 s), the prompt-boundary replan took 4.905 s, and the 15 decode steps
took 1.502 s (100.13 ms/token, 9.99 tok/s).

A second run at the same 5,000 slots and 262,144-token reserve prefilled
65,295 tokens (eight 8,192-token batches, 16 chunks installed) in 107.325 s
(608.4 tok/s), then spent 5.676 s at the prompt boundary and 1.301 s on 15
decode steps (86.73 ms/token, 11.53 tok/s).  Its prompt-phase cumulative hit
rate at the final switch was 23.13% and its expert slots ended at 4,714.

### Checks

- `cargo test --release`: 109 passed, 0 failed, 2 ignored.
- `cargo test --release --no-default-features --lib`: 74 passed, 0 failed.
- `nano_sparse_check cache`: `PASS`; the external shared-chunk cache matches
  the allocated cache for tokens on both sides of a 4,096-token boundary.
- `nano_moe_check experts`: PASS, 408,576 f32 outputs bitwise equal to CPU.
- `nano_moe_check router`: PASS.
- `eval-tokens --warmup` at a 262,144-token context reserve returned its one
  KV chunk at reset with expert slots restored from 4,984 to 5,000, then
  reacquired chunk 0.  Answers with and without sharing matched in the
  5,115-token generation and the 16,384-token prefill.

### Limits

- The 262K growth run used prompt batches and measured decode only at the
  end.  A full 262K-token decode sweep was not run; it would take more than
  an hour at the measured long-context step time.  The 5,115-token and
  65,295-token prompt runs supply the 5K and 64K decode comparisons under the
  same prompt and boundary-replan conditions.
- The long-context prompts were synthetic repetitions.  Prompt batches touch
  most experts in each layer.  The prompt-phase cumulative hit rate (about
  20-26%) and the single-token replay's 93.26% at the 4,352-token boundary are
  separate measurement paths, not one curve.  The decode hit rate for the
  final tokens was not isolated at intermediate contexts or at 260K, because
  the long generation logged cumulative prompt statistics and did not bracket
  the decode phase with warehouse snapshots.
- `--share-kv` is opt-in, assigns lent chunks round-robin, and cannot be
  combined with `--cpu-experts` or MTP.  Chunks are fixed at 40 MiB; the
  leftover bytes after the last expert slot in a chunk are not used.
- Most measured switches came from prompt batches.  The pause includes the
  stream drain, RAM D2H copies and table updates, but not the later RAM or
  SSD read if an evicted expert is selected again.  The reset path was
  checked with a one-chunk return (16 slots restored to expert storage);
  returning all 64 chunks would fill up to 1,281 slots synchronously, and
  that long-reset time was not measured.
- The 4,352-token replay's 45.3 tok/s and the 5,115-token prompt's 14.2 tok/s
  decode are different measurement paths: the replay uses a warmed single
  token stream, while the prompt run starts decode after a prompt-boundary
  replan.  Share and off were compared under the same conditions.

### Completion criteria

| Criterion | Result |
| --- | --- |
| One conversation grows from 4K to 262K with expert count, hit rate and tok/s changing smoothly | **Partially met:** one 260,115-token conversation installed all 64 chunks and expert slots fell 5,000 -> 4,984 -> 3,719 in 16-27 slot steps per chunk, which is smooth.  Hit rate and tok/s during growth are prompt-batch values: prompt-phase hit rate 20.7-25.9% and interval prompt throughput 519.75-633.62 tok/s (final partial batch 409.16).  Decode was measured at three contexts: 14.15 tok/s after the 5,115-token prompt, 11.53 tok/s after the 65,295-token prompt, and 9.99 tok/s after the 260,115-token prompt.  Intermediate decode hit rates and a full 262K decode sweep were not measured. |
| A chunk switch pauses for less than one token time | **Met:** maximum observed switch pause 5.174 ms; one token took 22.09 ms in the 4,352-token replay, 70.68 ms in the 5,115-token prompt run, 86.73 ms at 64K, and 100.13 ms at 260K.  Most switches occurred in prompt batches; the pause excludes the later RAM/SSD reload if an evicted expert is selected again. |
| Answers are the same as with the feature off | **Met for the compared scope:** the 5,115-token prompt + 32 generated tokens are token-for-token and text-identical; the 16,384-token prefill chose the same next token (1034).  The 260K generation was not compared with the off path, which would need to allocate all 2.5 GiB of lazy KV chunks on top of its 5,000-slot pool. |
