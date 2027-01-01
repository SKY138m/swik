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

## Official Nano quant formats

The runtime reads routed-expert geometry from the GGUF tensor table.  The
probe no longer substitutes a fixed IQ2_S expert total when the model is
absent or unreadable; the runtime's placement budget and expert map always use
the file's expert tensor sizes.  The routed-expert GPU and CPU kernels support
IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S.

The three official NemoChonk preview files in IQ2_S, IQ3_XXS and IQ3_S run
through the normal `nano_run generate` and `eval-tokens` paths without a
format switch.  `swik budget` read their GGUF expert totals directly (for
example 29,909,581,824, 32,740,737,024 and 35,609,640,960 bytes) and all
placement checks passed.  A minimal
`nano_run generate --model PATH --prompt Hello --n-gen 2` completed for each
file.

When the RAM budget plus VRAM slot capacity cannot hold every expert, startup
prints one line and continues, reading the missing experts from the model file
on demand:

```
[warehouse] RAM+VRAM capacity 23.648 of 33.164 GiB of experts; 9.516 GiB will be read from SSD on demand
```

The example is the default 1,000-slot IQ3_S run; the exact values depend on
the free RAM and slot count.

### Logits against the CPU reference

`nano_cpu` and `nano_run eval-tokens` evaluated the same 32-token sequence.
The per-format routed-expert kernels and down-copy path are bitwise equal to
the CPU implementation: `nano_cpu_expert_check random` reported 0 GPU or
kernel mismatches over 967,680 f32 values for all six formats.  The full-model
logits below still differ; the routed-expert kernels themselves are bitwise,
and the remaining difference is consistent with the existing GPU arithmetic
order and FP16 paths:

| Format | Argmax equal | Max abs | Mean abs | Mean KL |
| --- | ---: | ---: | ---: | ---: |
| IQ2_S | 30/32 | 3.736 | 0.121 | 0.0291 |
| IQ3_XXS | 32/32 | 3.781 | 0.098 | 0.0199 |
| IQ3_S | 30/32 | 1.832 | 0.082 | 0.0119 |

The IQ2_S baseline has the same kind of GPU/CPU spread (30/32 argmax equal;
max abs 3.736), so the IQ3_XXS/IQ3_S results are not a new quant-kernel
regression.  The full-model comparison is not a bitwise-answer claim.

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

This section was measured with the FP16 KV cache (`--kv f16`).  With the FP8
cache, now the default, a chunk takes 20.2 MiB instead of 40.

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

## Prompt reading: stage split and prompt-path batching

### Result

The prompt path now dequantizes each selected expert once per chunk, keeps the
prompt WMMA path for the shared expert, dense FFN and latent projections, uses
a transposed router gate for the batch router, and writes the hyper-connection
streams in place.  At the actual RAM 16 GiB settings that leave room in VRAM,
the measured times after model load were:

| Prompt | Slots | Chunk | Before (s) | Before tok/s | After (s) | After tok/s | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,192 | 5,500 | 8,192 | 15.382 | 532.6 | 10.579 | 774.3 | 1.45x |
| 32,768 | 1,000 | 32,768 | 50.513 | 648.7 | 30.174 | 1,086.0 | 1.67x |
| 256,000 | 1,000 | 32,768 | 476.680 | 537.0 | 320.047 | 799.9 | 1.49x |

The "before" rows are the pre-change prompt path measured on the same
machine with the binary saved before these changes.  The published task-15
values at those 1,000-slot conditions were 15.302 s (8K), 50.757 s (32K) and
569.081 s (256K); the pre-change binary measured 15.382 s, 50.513 s and
476.680 s.  The 256K difference is mostly long-context attention that was
already lower in the pre-change binary (166.653 s in the task-15 table and
93.253 s in the pre-change run); the cause of that earlier difference was not
isolated, and it is not counted in the gain below.

The model was `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` on Radeon
RX 9070 with `--ram-experts-gib 16` and the stored-count warm start.  The 8K
run used 5,500 slots (5,961 failed with HIP OOM; 5,500 left 1.97 GiB free).
The 32K before/after comparison used 1,000 slots.  At 2,000 slots, two runs
measured 29.518 s (1,110.1 tok/s) and 31.038 s, so 29.518 s is the best
observed; 2,500 slots fitted but measured 30.6 s, and 3,000 slots failed with
6.86 GiB free.  The 256K run used 1,000 slots and eight 32,768-token chunks.
Before the pinned host-staging
safety fix, repeated 8K runs reached 10.390 s (788.4 tok/s) and 32K reached
31.037 s; the post-fix runs used for the table above measured 10.579 s and
30.174 s, within the observed run-to-run spread plus a small event wait.
Model load took about 16 s and is not included.

### Stage split

Stage percentages are of the instrumented prompt total.  The instrumented
total is within 0.3% of the wall time in every row, and the stage rows sum to
100% of it.

| Stage | 8K s | 8K % | 32K s | 32K % | 256K s | 256K % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| router | 0.603 | 5.71 | 2.292 | 7.61 | 17.868 | 5.59 |
| copy / expert load | 3.146 | 29.79 | 5.304 | 17.62 | 68.826 | 21.55 |
| experts (shared, routed, combine) | 2.008 | 19.01 | 4.997 | 16.60 | 47.460 | 14.86 |
| GDP | 2.284 | 21.63 | 8.894 | 29.54 | 69.533 | 21.77 |
| attention | 0.990 | 9.37 | 5.252 | 17.45 | 91.962 | 28.79 |
| output | 0.002 | 0.02 | 0.002 | 0.01 | 0.002 | 0.00 |
| other (embeddings, stream reads, dense FFN, host work) | 1.528 | 14.47 | 3.365 | 11.18 | 23.761 | 7.44 |
| **sum** | **10.561** | **100.00** | **30.105** | **100.00** | **319.411** | **100.00** |
| wall after load | 10.579 | | 30.174 | | 320.047 | |

`experts` includes the shared expert, routed WMMA up/down, gather/quantize/
scatter and the latent combine.  `other` includes the latent down projection,
hyper-connection reads/writes, embeddings, dense FFN and the remaining host
work.

The `copy` phase can be split further using the prompt-only warehouse counters.
The SSD time is the time spent inside file reads; the H2D/D2H columns are the
bytes copied to and from VRAM.  The remainder of `copy` is stream wait,
eviction and host bookkeeping.

| Prompt | copy s | SSD read s | SSD GiB | H2D GiB | D2H GiB | H2D+D2H GiB/s* |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 3.146 | 1.778 | 3.870 | 13.090 | 7.089 | 14.8 |
| 32K (1,000 slots) | 5.304 | 3.109 | 6.937 | 19.468 | 2.381 | 10.0 |
| 256K (32K chunks, final) | 68.826 | 49.472 | 112.120 | 142.759 | 16.057 | 8.2 |
| 256K (30K-chunk diagnostic) | 77.141 | 55.952 | 126.899 | 159.260 | 18.009 | 8.4 |

\* `(H2D+D2H) / (copy - SSD read)`; transfers overlap with file reads, so this
is an aggregate effective rate, not a pure PCIe peak.  The effective SSD read
rate was 2.18-2.27 GiB/s across the rows.  The 256K diagnostic used 30,000 token
chunks (nine chunks, the last exactly 16,000 tokens); its total was 342.164 s
(748.2 tok/s), 22.1 s slower than the eight 32,768-token chunks because each
additional chunk reloads the active experts.  It was measured before the final
pinned host-staging event fix; that fix changes the expert copy wait, not the
attention/indexer trend in the per-chunk table.

### What changed, and the measured gain at 8K

The changes were measured cumulatively at 8K with 5,500 slots and the same
warm counts, so each row is the previous row plus the named change.

| Change | 8K time (s) | tok/s | Change vs previous |
| --- | ---: | ---: | ---: |
| pre-change prompt path | 15.382 | 532.6 | - |
| reuse per-subchunk index/weight buffers, dequantize up/down once per expert, group cap 256 -> 1024, fused hyper-connection reads | 15.106 | 542.3 | -0.276 s |
| WMMA prompt path for shared expert, dense FFN and latent down/up | 10.758 | 761.5 | -4.348 s |
| transposed gate for the batch router | 10.687 | 766.5 | -0.071 s |
| in-place hyper-connection write | 10.562 | 775.6 | -0.125 s |
| pinned host-staging copy-event safety fix (final code) | 10.579 | 774.3 | +0.017 s vs the in-place run (within variation) |

The same stage split before and after the change at all three lengths:

| Stage | 8K before | 8K after | 32K before | 32K after | 256K before | 256K after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| router | 0.872 | 0.603 | 3.142 | 2.292 | 24.528 | 17.868 |
| copy / expert load | 3.171 | 3.146 | 5.150 | 5.304 | 66.243 | 68.826 |
| experts | 4.731 | 2.008 | 17.114 | 4.997 | 142.935 | 47.460 |
| GDP | 2.312 | 2.284 | 8.914 | 8.894 | 69.885 | 69.533 |
| attention | 0.993 | 0.990 | 5.389 | 5.252 | 93.253 | 91.962 |
| output | 0.001 | 0.002 | 0.002 | 0.002 | 0.002 | 0.002 |
| other | 3.284 | 1.528 | 10.732 | 3.365 | 79.270 | 23.761 |
| **wall** | **15.382** | **10.579** | **50.513** | **30.174** | **476.680** | **320.047** |

The large step is the WMMA dense/shared/latent path.  In the cumulative 8K run
that added it, the expert stage fell from 4.403 s to 1.828 s (shared expert
2.685 s -> 0.462 s, combine 0.388 s -> 0.033 s), and `other` fell from
3.311 s to 1.537 s; these are the step-run numbers, not the final table
values (the final table is from the later binary with the pinned-staging
event).  In the next step, the router stage fell from 0.865 s to 0.601 s with
the transposed gate while preserving each expert's `__fadd_rn` accumulation
order: the gate is transposed at load and the kernel reads
`gate_t[j * n_expert + expert]` in increasing `j` order.
The in-place write reads all three input stream values before writing any
output, so it uses the same arithmetic as the out-of-place kernel.  The
pre-change binary at 32K measured 50.513 s (648.7 tok/s) with the same
1,000-slot setting, and its stage split was router 3.142, copy 5.150,
experts 17.114, GDP 8.914, attention 5.389, other 10.732 s.  The prompt-path
changes reduced the 32K expert and other stages with the same code; the
2,000-slot setting gave the best 32K run (29.518 s, 1,110.1 tok/s).  At 256K
the reductions were experts 142.935 s -> 47.460 s, other 79.270 s -> 23.761 s
and router 24.528 s -> 17.868 s; copy, GDP and attention were effectively
unchanged.

The per-subchunk index and weight rows use pinned host staging and a copy
event: the event is waited before that host buffer is reused, and the last
event is waited before the function returns, so an asynchronous H2D copy never
reads a host buffer that has already been overwritten or freed.  The event is
recorded after the small copy and before the expert compute, so waiting for it
does not wait for the compute queued after that copy (it still waits for
earlier work on the stream).

The new HIP kernels were inspected through the AMDGPU metadata in the
compiled objects for both gfx1200 and gfx1201.  All kernels in `hip/nano.hip`
and `hip/nano_moe.hip` have zero VGPR spills, zero SGPR spills and zero
private segment bytes.  The new in-place stream-write kernel uses 15 VGPRs
and 18 SGPRs; the batch router uses 12 VGPRs and 34 SGPRs.

### 256K per-chunk behaviour

The 256K run was repeated with 30,000-token chunks so the last chunk is
exactly the last 16,000 tokens.  The first 16K was also run alone at the same
1,000-slot setting.  Per-token attention and copy times grow with context;
the other stages per token stay nearly flat (router 0.070-0.073 ms, GDP
0.272-0.274 ms, experts 0.17-0.22 ms).  The last 16K is therefore slower
because the indexer/attention scan grows and because a small chunk pays the
same expert reload cost for fewer tokens.

| Chunk | Tokens | Start context | Wall s | tok/s | attention s | attention ms/token | copy s | copy ms/token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 30,000 | 0 | 29.948 | 1,001.7 | 4.772 | 0.159 | 6.066 | 0.202 |
| 2 | 30,000 | 30,000 | 35.301 | 849.8 | 7.316 | 0.244 | 9.232 | 0.308 |
| 3 | 30,000 | 60,000 | 37.472 | 800.6 | 9.977 | 0.333 | 8.866 | 0.296 |
| 4 | 30,000 | 90,000 | 40.358 | 743.3 | 12.540 | 0.418 | 9.188 | 0.306 |
| 5 | 30,000 | 120,000 | 45.551 | 658.6 | 16.845 | 0.561 | 9.361 | 0.312 |
| 6 | 30,000 | 150,000 | 41.425 | 724.2 | 13.441 | 0.448 | 8.796 | 0.293 |
| 7 | 30,000 | 180,000 | 41.769 | 718.2 | 14.589 | 0.486 | 8.702 | 0.290 |
| 8 | 30,000 | 210,000 | 42.370 | 708.0 | 15.476 | 0.516 | 8.420 | 0.281 |
| 9 | 16,000 | 240,000 | 27.969 | 572.1 | 8.646 | 0.540 | 8.509 | 0.532 |

The first 16K run alone took 19.047 s (860.2 tok/s) with attention 2.179 s
(0.133 ms/token) and copy 5.697 s (0.348 ms/token).  The last 16K chunk of the
30K-chunk run took 27.969 s (572.1 tok/s) with attention 8.646 s
(0.540 ms/token), 4.1x the first-16K per-token attention, and copy 8.509 s
(0.532 ms/token).  Attention/indexer growth is the main reason the late
chunks are slower; the per-chunk expert reload is the main reason a chunk
boundary costs so much.  The eight 32,768-token chunk run was faster overall
because it pays that boundary cost eight times instead of nine.

### 30K followed by 1K, 2K and 4K appends

The prompt was extended on the same state after the first 30,000 tokens.  The
table reports the append chunk itself (the time until the first token produced
from the appended tokens), the total time from the start of the 30K prompt
until that token, and the throughput of the whole 30K + append sequence.
"append TTFT" excludes the 16 s model load.

| Append | 30K chunk s | Append chunk s | Append tok/s | Append TTFT s | Total prompt s | Total tok/s | Next token |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1K | 29.080 | 8.634 | 118.6 | 8.634 | 37.714 | 822.6 | 1046 |
| 2K | 28.320 | 8.290 | 247.0 | 8.290 | 36.610 | 875.4 | 22362 |
| 4K | 27.851 | 8.778 | 466.6 | 8.778 | 36.629 | 930.8 | 69242 |

The append chunks spent 4.7-6.2 s of their 8.3-8.6 s in `copy`: with 2,000
slots the prompt batch path reloads most active experts for only 1,024-4,096
new tokens, so the append throughput is dominated by expert reload rather
than attention or GDP.  The prompt batch path still has no CPU/PCIe split for
these short additions; `prefill` rejects `--cpu-experts`.  This is the main
thing to fix for the 1K-4K tool-result case.  These append runs were measured
on the final pinned-staging binary.

### Answers

The next token after reading was 1073 at 8K, 1073 at 32K and 7435 at 256K,
the same as the pre-change binary and the task-15 results.  The prompt dense
FFN, shared expert and latent projections now use the FP16 WMMA path instead
of the Q8_1 quantized matmul; that changes the arithmetic order and therefore
can change logits, but the selected next token is unchanged on all three
measured prompts.  The routed experts still use WMMA on Q8_K activations.
The router gate
transposition preserves the router's per-expert `__fadd_rn` order, and the
in-place stream write preserves the out-of-place stream-write arithmetic.
The routed-expert group cap changed from 256 to 1024, and the shared, dense
and latent projections moved to FP16 WMMA; the logits are therefore not
bitwise identical to the old path.  A separate 211-token Korean/English/code prompt with 8 generated
tokens produced a byte-identical `generated.txt` with the pre-change and new
binaries (prompt time 3.900 s vs 3.799 s).  The MTP draft path was also run
with `--mtp-draft 1 --mtp-experts 128`: the old and new binaries generated the
same 8 tokens, and the MTP-on and MTP-off generations matched; both MTP runs
had 6 rounds, 6 drafted, 2 accepted and 8 emitted tokens, so the transposed
draft router gate did not change the draft decisions.  The 1K/2K/4K append
next tokens (1046 / 22362 / 69242) also match the pre-change binary.

### Checks

- `cargo test --release`: 114 passed, 0 failed, 2 ignored.
- `cargo test --release --no-default-features --lib`: 79 passed, 0 failed.
- Last-position logits at 8K, old vs new: maximum absolute difference 0.638,
  mean absolute difference 0.069, mean signed difference -0.039, RMSE 0.087;
  next token 1073 unchanged.  The top-5 set was the same, but ranks 4 and 5
  swapped (old: 3843 then 20561; new: 20561 then 3843).  This is the expected
  effect of the FP16 WMMA shared/dense/latent path changing the accumulation
  order; it is not a bitwise-identical result.
- The same 32K prompt with a 32,768-token chunk vs a 30,000-token chunk
  (30,000 + 2,768): maximum absolute logit difference 6.286, mean absolute
  difference 0.653, mean signed difference -0.376, RMSE 0.811; next token 1073
  unchanged, but the top-5 set differed at rank 5 (32K chunk: 120784; 30K
  chunk: 20561).  The old binary shows the same effect: maximum absolute
  difference 6.341, mean absolute difference 0.755, mean signed difference
  -0.561, RMSE 0.918, next token 1073, and the same top-5 set difference
  (120784 vs 20561).  Changing the chunk size changes the routed-expert
  grouping and WMMA accumulation; this chunk-size sensitivity predates the
  current change, and the logits are not chunk-size invariant in either
  binary.
- Old vs new at 32K with a 32,768-token chunk: maximum absolute difference
  0.596, mean absolute difference 0.104, RMSE 0.123, next token 1073; the
  top-5 set was the same, with ranks 4 and 5 swapped (old: 120784 then 3843;
  new: 3843 then 120784).  With a 30,000-token chunk the old/new maximum was
  0.630, mean 0.114, the top-5 order was unchanged, and the next token was
  1073.  The old/new 256K comparison is only the next token (7435 on both);
  the 256K logit row was not compared.
- The generated text check above is a single 211-token prompt; it is not a
  guarantee that every prompt will produce identical logits because the FP16
  WMMA path changes the arithmetic order.

### 3,000 tok/s target

The target was not reached at any of the three lengths.  The table gives the
stage that already exceeds the target-time budget and the resulting upper
bound if every other stage were made free, under the current design and the
measured settings.

| Prompt | Target time | Measured wall | Blocking stage | Upper bound from that stage |
| ---: | ---: | ---: | --- | ---: |
| 8K | 2.73 s | 10.579 s | copy 3.146 s | 2,604 tok/s |
| 32K | 10.92 s | 30.174 s | GDP + attention 14.146 s | 2,316 tok/s |
| 256K | 85.33 s | 320.047 s | GDP + attention 161.495 s | 1,585 tok/s |

At 8K, copy alone is 3.146 s, of which 1.778 s is SSD read and 1.368 s is
H2D/D2H and wait; the target needs the whole prompt in 2.73 s.  At 32K, GDP
(8.894 s) plus attention (5.252 s) already exceeds 10.92 s.  At 256K,
attention alone (91.962 s) exceeds the 85.33 s target, and GDP plus attention
is 161.495 s; even with GDP made free, attention alone would cap throughput
at 2,784 tok/s.  The table uses the sum of the stages that already exceed the
target (copy at 8K, GDP+attention at 32K and 256K).

The next steps for the target are the GDP recurrence and the sparse-attention
/indexer kernels at 32K and 256K, and either a larger effective token chunk or
a way to avoid reloading all active experts when only part of VRAM fits.  The
8K copy number is the clearest limit of the current batch design: 13.09 GiB
H2D and 7.089 GiB D2H are moved for an 8,192-token prompt, and the 5,500-slot
pool is the largest that fits with 16 GiB of RAM.

### Completion criteria

| Criterion | Result |
| --- | --- |
| Stage times sum to at least 95% of the total at 8K, 32K and 256K | **Met:** the stage rows sum to 100% of the instrumented totals (10.561 s, 30.105 s, 319.411 s), which are within 0.3% of wall time (10.579 s, 30.174 s, 320.047 s). |
| Before/after table for each fix | **Partially met:** the WMMA projection path, transposed router, in-place write and pinned host staging each have a cumulative 8K row; the first four changes (buffer reuse, dequantize once per expert, group cap and fused reads) were applied and measured as one step.  All three lengths have a before/after stage table.  The 32K before row is the pre-change binary at the same slots; the 256K before row is the pre-change binary, with the published task-15 baseline noted separately. |
| 1K, 2K and 4K appended after 30K: tok/s and time to first token | **Met:** append 118.6 / 247.0 / 466.6 tok/s, append TTFT 8.634 / 8.290 / 8.778 s; total prompt TTFT 37.714 / 36.610 / 36.629 s after model load. |
| Answers after reading are the same, or differences are explained | **Partially met:** next tokens 1073 / 1073 / 7435, append next tokens 1046 / 22362 / 69242 and the 211-token generated text match the pre-change binary.  Old/new logits differ slightly at 8K and 32K (max 0.64, mean <=0.11); chunk-size logits differ more (max ~6.3) but the old binary shows the same difference.  The reason is the FP16 WMMA/grouped-expert arithmetic order.  The 256K old/new logits were not compared (only the next token); see Checks. |
| 3,000 tok/s at 8K, 32K and 256K, or the blocker and upper bound | **Partially met:** 774.3 / 1,086.0 / 799.9 tok/s at the matched before/after settings (the best observed 32K run was 1,110.1 tok/s at 2,000 slots, before the pinned-staging event fix).  The blockers and per-stage upper bounds are above: 8K copy 2,604 tok/s, 32K GDP+attention 2,316 tok/s, 256K GDP+attention 1,585 tok/s (attention alone would still cap 256K at 2,784 tok/s). |

## Memory pressure and host-copy staging

### What was audited

The Nano inference path was checked for host pointers passed to GPU copies
(`DeviceBuf::from_slice`, `copy_from_host`, `copy_prefix_h2d` and
`memcpy_h2d_async`): `mmap` tensor views, decoded `Vec`/`Box` memory, stack
temporaries and the expert warehouse's RAM ranges.  This audit covers the
Mistral 5 Nano non-MTP path; MTP drafting and the separate Glimmer 30B engine
are outside this task and retain some pageable copies, listed below.  In the
non-MTP Nano path, the audited copies now use pinned host staging; the
warehouse records and falls back only if a pinned allocation fails.  The
expert warehouse already used pinned RAM and a pinned staging buffer when
`--pinned-ram` is
selected; the startup probe on this PC selects it (`pin_ram=true` in the
saved probe cache), and the pressure runs below pass `--pinned-ram`
explicitly.

| Copy path | Source before | After |
| --- | --- | --- |
| Model weight upload, quantized (`GpuQuantMatrix::upload_with_layout`) | raw `mmap` slice (`gguf.tensor_bytes`) passed to `DeviceBuf::from_slice` | 64 MiB pinned staging chunks in `gpu::upload_bytes_pinned`; each chunk is completed before the staging buffer is reused |
| Model weight upload, f32 vectors (router gate and transposed gate, norms, GDP weights, sparse index projection, output norm) | decoded `Vec<f32>` passed to `DeviceBuf::from_slice` | `gpu::upload_slice_pinned` through pinned staging |
| Nano embedding streams (`forward_token`, `forward_prompt_chunk`, `forward_verify`) | pageable `Vec<f32>` passed to `DeviceBuf::from_slice` | pinned `HostPinnedBuf` in `upload_streams_pinned`; a `GpuEvent` records the H2D copy and a drop guard waits for it before the pinned buffer is freed |
| Expert RAM to VRAM (`enqueue_h2d_from_ram`) | pinned RAM with `--pinned-ram`; pageable fallback staged through the warehouse staging buffer | same; pinned RAM is the measured path.  A failed RAM pin records `pinned_fallback` and stages through a pinned staging buffer; if that allocation also fails, the warehouse records `staging_pageable` and uses a pageable staging buffer |
| Expert table updates | initial table from pageable `Vec`; changed entries from a pinned update buffer | initial table and changed entries use `gpu::upload_slice_pinned` / the pinned update buffer.  If the pinned update allocation itself fails, the rare fallback copies individual changed entries from the pageable mirror |
| Candidate router outputs, combine weights, per-subchunk index/weight rows, CPU expert down outputs | some per-token buffers were pageable (`combine_weights_host`, `cpu_down_host`, force-resident ids) | persistent pinned `HostPinnedBuf`s; per-subchunk rows use pinned staging and a copy event |
| Sparse cache address tables and per-chunk sparse index arrays | pageable `Vec<u64>` / `Vec<i32>` | persistent pinned staging (`PinnedUpload`); the host arrays are retained until the last copy event completes, and the copies do not block kernel launch |

The remaining pageable H2D calls in Nano are the MTP draft path (outside this
task's scope), diagnostic binaries and tests, and the warehouse's rare
fallbacks when a pinned allocation fails (RAM range, staging buffer or table
update).  The Glimmer 30B engine's own token/position copies are also outside
the Nano path.  The 8K, 32K and
211-token checks below exercised the non-MTP Nano path; the RAM/VRAM pressure
runs did not stall.  The `nano_mem_hog` helper and
`benchmarks/nano_cpu/memory_pressure.py` orchestrate an external RAM or VRAM
hog while `generate` keeps decoding.

### Expert slot release

Driver free VRAM was read from `mem_info_vram_total - mem_info_vram_used`
after loading the model with `--no-warm-start`, a 1,025-token context and
8 GiB RAM expert limit.  The slot pools are freed with their `DeviceBuf`s;
there is no virtual-memory reservation path in this code (the warehouse uses
one `hipMalloc` buffer per layer), so reducing the slot count releases VRAM
immediately.  There is no runtime slot-shrink path: the slot count is fixed
when the model is constructed, so this comparison uses separate engine
starts at each count.  The measured driver values were:

| Expert slots | Slot bytes | Driver free VRAM |
| ---: | ---: | ---: |
| 1,000 | 1.943 GiB | 10.771 GiB |
| 2,000 | 3.886 GiB | 8.811 GiB |
| 3,000 | 5.828 GiB | 6.876 GiB |
| 4,000 | 7.772 GiB | 4.915 GiB |
| 5,000 | 9.715 GiB | 2.977 GiB |

Each additional 1,000 slots reduced free VRAM by about 1.96 GiB, matching the
slot allocation.  This confirms that reducing expert slots increases the free
VRAM reported by the driver, rather than leaving it reserved.

### Ten-minute pressure runs

Both runs used the 211-token Korean/English/code prompt from the prompt-path
check, `generate` with `--ignore-eos`, `--pinned-ram`, the stored-count warm
start, and a hog that started 20 s after the engine.  The RAM run used 5,500
slots and 16 GiB RAM experts with a 10 GiB anonymous RAM hog; the VRAM run
used 4,000 slots and 16 GiB RAM experts with a 1.5 GiB VRAM hog (the lower
slot count left room for the prompt and KV state while the hog held its
memory).  The after window was 60 s after the hog exited.
The machine has 24 GiB of swap (25,165,816 KiB).  Swap was already 10.84 GiB
in use at the start of the RAM run and 10.91 GiB at the start of the VRAM
run; the absolute values below include that pre-existing state, so the
pressure response is the change during each run.
The engine wrote a progress line every 30 s via `--progress-seconds 30`, and
`benchmarks/nano_cpu/memory_pressure.py` launched both processes, sampled
`/proc/meminfo`, swap and the driver free VRAM, and stopped them after the
window.

#### RAM 10 GiB

The RAM run used 5,500 slots, 16 GiB of RAM experts with `--pinned-ram`, and
a 10 GiB anonymous hog held for 600 s after a 20 s delay.  The engine was
still decoding when the harness stopped it after 662.5 s; the hog exited 0
and the engine log had no `Error:` or panic.  The 211-token prompt read
through the pressure and produced 18,309 tokens.  Available RAM fell from
24.5 GiB at process start to 11.2 GiB before the hog started, and the hog
immediately compressed it further:

| Metric | Before hog | During hog | After hog (60 s) |
| --- | ---: | ---: | ---: |
| Available RAM | 11.2-24.5 GiB | min 0.67, mean 8.08 GiB | min 9.86, mean 12.54 GiB |
| Swap used | 10.84 GiB | max 13.84, mean 13.67 GiB | 11.14 GiB |
| Driver free VRAM | 1.96 GiB after load | 1.56-1.83, mean 1.71 GiB | 1.56 GiB |
| Decode tok/s | - | mean 31.5 (30.2-33.5) | mean 30.3 (30.1-30.5) |

The prompt was the only request in flight; the model loaded in 17.8 s and
its first progress line (30 s of decode already elapsed) arrived at 92.0 s,
so prompt reading and the boundary replan took about 44 s under the RAM hog.
The largest gap between progress lines was 30.5 s, essentially the 30 s
reporting interval,
so the engine did not stall.  The 600 s hog pushed about 3.0 GiB into swap
above the engine load baseline, and swap settled at 11.14 GiB when the hog
exited; the warehouse evicted its RAM cache as intended and the engine kept
decoding.

#### VRAM 1.5 GiB

The VRAM run used 4,000 slots (the lower slot count left room for the prompt
and growing KV state while the external hog held 1.5 GiB), 16 GiB of RAM
experts and the same prompt and 600 s hog duration.  The engine generated
20,489 tokens and was still decoding when the harness stopped it after
657.0 s; the hog exited 0 and the engine log had no `Error:` or panic.

| Metric | Before hog | During hog | After hog (60 s) |
| --- | ---: | ---: | ---: |
| Available RAM | 12.1-24.6 GiB | min 7.33, mean 8.24 GiB | min 7.57, mean 8.44 GiB |
| Swap used | 10.91 GiB | 10.89-10.91 GiB | 10.89 GiB |
| Driver free VRAM | 4.79 GiB after load | min 2.77, mean 2.87 GiB | 4.44 GiB |
| Decode tok/s | - | mean 32.6 (31.1-33.3) | mean 32.5 (32.5-32.6) |

The hog's own log reported free VRAM 4.399 -> 2.898 GiB when it allocated
1.5 GiB; the steady-state free value during the run was 2.77 GiB at its
lowest and 2.87 GiB on average.  The model loaded in 18.5 s; the engine's
first progress line (30 s of decode already elapsed) arrived at 56.5 s, so
prompt reading and the boundary replan took about 8 s under the VRAM hog.
The largest gap between progress lines was 30.5 s, again essentially the
reporting interval.  The engine's prompt reading and decode both crossed the
VRAM shortage without an allocation error.  The 1.5 GiB was released when
the hog exited, and the engine's free VRAM returned to 4.44 GiB after
the generated KV grew.

### No-hog baselines and completed answers

A no-hog baseline with the same 211-token prompt, `--ignore-eos`, 16 GiB of
RAM experts and `--pinned-ram` generated 2,000 tokens at each of the two slot
counts.  The progress lines reported 42.4 tok/s at 5,500 slots and 33.1 tok/s
at 4,000 slots:

| Baseline | Prompt reading | Prompt boundary | Decode | generated.txt |
| --- | ---: | ---: | ---: | ---: |
| 5,500 slots | 3.628 s | 4.370 s | 47.445 s | 7,983 bytes |
| 4,000 slots | 3.801 s | 4.318 s | 60.342 s | 7,983 bytes |

The two baselines produced identical files.  A separate 512-token run with the
same engine settings completed while each hog was active; the hog started
20 s after the engine, as in the 10-minute runs.  Each wrote 1,881 bytes that
matched the first 1,881 bytes of both baselines:

| Pressure run | Prompt reading | Prompt boundary | Decode | generated.txt |
| --- | ---: | ---: | ---: | ---: |
| RAM 10 GiB | 6.503 s | 22.979 s | 17.685 s | 1,881 bytes, prefix match |
| VRAM 1.5 GiB | 3.633 s | 4.366 s | 16.334 s | 1,881 bytes, prefix match |

The hogs were active during decode; the VRAM hog reported free VRAM
4.484 -> 2.984 GiB.  The RAM pressure made prompt reading and the prompt
boundary replan slower (6.5 s and 23.0 s versus 3.6 s and 4.4 s without a hog),
but they completed and the answer matched.  The 10-minute RAM run's decode
rate fell to 31.5 tok/s during the hog and stayed at 30.3 tok/s in the 60 s
after-window, about 26% and 29% below the 42.4 tok/s baseline; the 10-minute
VRAM run's 32.6 tok/s during the hog and 32.5 tok/s after were within about
2% of the 33.1 tok/s baseline.
The RAM after-window rate remained 29% below the baseline even though
available RAM recovered; the cause was not isolated, and the 60 s window
does not establish a recovery time.

### Limits

- The remaining pageable H2D calls are the MTP draft path, the Glimmer 30B
  engine's own token/position copies, diagnostic binaries/tests, and the rare
  warehouse fallbacks when a pinned allocation fails (RAM range, staging
  buffer or table update).  They were not exercised by the pressure runs; the
  non-MTP Nano path is pinned.
- The pinned allocations succeeded in these runs; the rare warehouse
  `pinned_fallback`/`staging_pageable` paths were inspected in code but not
  forced.
- The opt-in per-layer MoE HIP graphs allocate all scratch before capture and
  issue no host upload, event record or `PinnedUpload` during capture; the
  decode path creates no event when no sparse selection arrays are staged.
  `--moe-graph` was not enabled in the pressure runs.
- Model load measured 16.7-18.5 s in the final runs, compared with about
  16.1 s before this change.  The pinned staging adds a one-time weight-load
  copy; it is not a decode cost.
- The 10 GiB RAM run pushed about 3.0 GiB of swap above the 10.84 GiB load
  baseline and evicted the warehouse RAM cache; this is the intended pressure
  response.  Swap settled at 11.14 GiB after the hog exited.
- Measuring how long decode takes to recover after RAM pressure is a
  follow-up; the 60 s after-window ended at 30.3 tok/s versus the 42.4 tok/s
  baseline.
- The engine does not shrink expert slots at runtime; 4,000 slots was a
  startup setting chosen so the 1.5 GiB hog could fit while prompt and KV
  state grew.  The test covers serving with the external 1.5 GiB allocation,
  not automatic slot reduction.  The 5,500-slot configuration was not run
  for 10 minutes with the 1.5 GiB hog.
- The 10-minute runs were stopped by the harness after the after-window, so
  their long generated continuation was not compared.  A separate 512-token
  generation that completed under each hog is compared with a no-hog
  baseline above.

### Checks and completion criteria

- `cargo test --release`: 114 passed, 0 failed, 2 ignored.
- `cargo test --release --no-default-features --lib`: 79 passed, 0 failed.
- Prompt-path checks after the final change: 8K (5,500 slots) measured
  9.495 s (862.8 tok/s) and 32K (1,000 slots) measured 31.354 s
  (1,045.1 tok/s); both selected token 1073, matching the pre-change
  answers.  Earlier runs in this task measured 10.595 s and 30.954 s after
  the first pinned-copy change; the final 8K run is faster after the
  asynchronous sparse staging rework and the 32K difference is within
  run-to-run variation.
- The 211-token Korean/English/code prompt with 8 generated tokens produced
  byte-identical `generated.txt` to the prompt-path run before this change
  (prompt_time 4.495 s, decode_time 0.392 s, 7 decode steps).
- The VRAM hog's own log during the 10-minute run reported free VRAM
  4.399 -> 2.898 GiB for its 1.5 GiB allocation; a standalone 3 s run
  reported 15.540 -> 14.040 GiB.
- Both 10-minute runs ended with `errors: []`, hog return code 0, and no
  `Error:`/panic in the engine log.  The engine was still running when the
  harness stopped it after the 60 s after-window (return code -15).

| Criterion | Result |
| --- | --- |
| Run both sudden-memory tests for 10 minutes without a stop or error | **Met:** the 10 GiB RAM and 1.5 GiB VRAM hogs ran for 600 s each; the engine kept serving and had no error or panic, even when available RAM reached 0.67 GiB in the RAM run. |
| tok/s, swap use and free VRAM during and after the tests | **Met:** RAM run 31.5 tok/s during / 30.3 after, swap 13.67 GiB mean (13.84 max) during / 11.14 after, free VRAM 1.71 during / 1.56 after; VRAM run 32.6 tok/s during / 32.5 after, swap 10.90 GiB throughout, free VRAM 2.87 during / 4.44 after. |
| Answers are the same as before | **Met:** next token 1073 at 8K/32K and the 211-token generated text are unchanged, and 512-token generations that completed under the RAM and VRAM hogs matched the no-hog baseline prefix byte-for-byte.  The 10-minute runs themselves were terminated while decoding, so their long continuations were not captured. |
| Host pointers passed to GPU copies are pinned | **Met for the Mistral 5 Nano non-MTP path:** model weights (quantized and f32 vectors), embedding streams, expert RAM/staging/tables, router outputs, combine weights, sparse index arrays and CPU expert outputs use pinned staging or persistent pinned buffers.  Remaining pageable copies are MTP drafting (out of scope), the Glimmer 30B engine's own token/position copies (out of scope), diagnostic binaries/tests, and the rare warehouse fallbacks when a pinned allocation fails (RAM range, staging buffer or table update). |

## Prompt handoff and long-prompt hit counts

### What changed

The Mistral 5 Nano GPU-only prompt path does not borrow expert slots for a
separate prompt buffer: the prompt batch scratch is its own per-chunk
`DeviceBuf`, and the expert slots hold the prompt experts themselves.  The
post-prompt work in the previous path was a synchronous VRAM replan followed
by a RAM prefetch, both before the first token was emitted.  In the baseline
runs that VRAM part took 1.771 s (1K prompt, 5,500 slots) and 1.154 s (32K
prompt, 1,000 slots), and the RAM prefetch took 5.413 s and 3.739 s.

With `--defer-prompt-refill`, the non-MTP GPU-only `generate` path does three
things (the option is off by default; the "after" rows below were measured
with this path active):

- It emits the first token immediately after the prompt read, before the
  post-prompt plan and before any copy.
- It queues the post-prompt refill without copying: missing VRAM targets with
  a positive prompt score in descending score order, then the RAM prefetch
  order.  Zero-score VRAM targets are left alone because their slots already
  hold an equally scored resident.  Each VRAM target is rechecked against the
  current replacement victim when processed and dropped if it no longer beats
  that resident.
- It runs a small 1 ms slice immediately after the first token, then a bounded
  slice (at most one VRAM target and one RAM expert, checking the 1 ms budget
  between items) after each later emitted token.  The remaining queue is
  finished after the answer.  Refill calls do not count toward `ensure_calls`
  or `vram_hits`, so the hit-rate window stays decode-only.

The task's first-token wording assumes a separate prompt buffer whose slots
are borrowed.  This engine has no such loan: the prompt scratch is separate
and the expert slots hold the prompt experts.  The post-prompt VRAM placement
is therefore the resident-set update for the next token, and the final path
defers both that placement and the RAM prefetch.  A hybrid that performed
the VRAM placement before the first token was measured and not kept; it made
the second-token gap and the after-answer RAM drain worse (see Limits).

MTP and CPU-expert paths keep the synchronous boundary.  The prompt scratch is
still fixed by the matrix dimensions and is not part of the expert slots;
prompts of 100 tokens or fewer do not use the batch path.  The Atomic-style
"smaller prompt buffer for short follow-ups" item has no separate engine
counterpart in this design.

### Prompt batch ordering experiment

The prompt batch processes active experts in expert id order.  A temporary
switch also tried sorting them by projected score per byte so the highest
score experts would stay resident after the last chunk.  In an A/B with all
post-prompt work deferred, one run each, the sorted run reduced missing VRAM
targets from 2,503 to 820 at 1K and from 915 to 149 at 32K, and at 256 tokens
it gave 90.12% vs 88.64% hit and 29.69 vs 25.06 tok/s at 1K, and 50.81% vs
50.76% hit and 12.97 vs 12.00 tok/s at 32K.  The 1K and 32K 256-token answers
matched, but on longer language prompts the sorted run changed answers:
`ko-06` first differed at token 113 (53699 vs 43779) and `en-05` at token 25
(47429 vs 39250), while `code-04` matched.  Because the task requires the
answers to stay the same, the sorting experiment was removed; the prompt
batch and its arithmetic order are unchanged.  After removal, the final
binary matched the before binary token for token on the 305-token Korean
`ko-06` and 345-token English `en-05` prompts.

### Twenty fresh 8K starts

The same 8,192-token prompt was read from a fresh process 20 times with the
pre-change build, 5,500 slots, 16 GiB of RAM experts, saved counts and one
8,192-token chunk.  The
prefill times in seconds, in ascending order, were:

```text
9.297 9.327 9.335 9.382 9.498 9.874 9.975 10.010 10.230 10.259
10.434 10.501 10.567 10.601 10.608 10.627 10.673 10.676 10.699 10.779
```

The mean was 10.168 s, the median 10.346 s and the standard deviation 0.537 s.
The largest one-dimensional gap was 0.376 s between the fifth and sixth runs,
but the slower side spans 9.874-10.779 s and the 9.87/9.98/10.01 runs fill the
middle; there was no clean two-cluster split.  The compute stream is created
before the model, the router stream in the MoE model, and the worker pool and
CPU-expert copy stream after both, so the queue creation order was already
fixed.  The queue-order change was skipped and no second distribution was run.

### First and second token, 1K and 32K

TTFT is measured from the start of prompt reading; model load (17.4-18.3 s in
these runs) is separate.  The 1K prompt had 1,029 raw tokens, 5,500 slots,
context 2,048 and an 8,192-token chunk.  The 32K prompt had 32,758 raw tokens,
1,000 slots, context 33,030 and a 32,768-token chunk.  Both used 16 GiB RAM
experts, saved counts, `--raw` and `--n-gen 2`.  "Before" is one run with the
previous path; "after" is the final binary and is the median of three runs
(range in parentheses).  The after boundary is only the scheduling time; the
small first refill slice is inside the second-token gap.

| Path | 1K before | 1K after | 32K before | 32K after |
| --- | ---: | ---: | ---: | ---: |
| prompt read | 7.893 s | 7.818 s (7.563-7.856) | 36.144 s | 36.661 s (36.658-37.168) |
| post-prompt boundary | 7.190 s | 0.003 s | 4.898 s | 0.004 s |
| first token | 15.083 s | 7.818 s (7.563-7.856) | 41.042 s | 36.661 s (36.658-37.168) |
| second-token gap | 0.616 s | 0.078 s (0.077-0.078) | 0.852 s | 0.214 s (0.209-0.214) |
| one decode step | 0.618 s | 0.073 s (0.072-0.073) | 0.854 s | 0.191 s (0.186-0.191) |

The cost is explicit: the first token and second-token gap improve, but decode
throughput and the 256-token post-prompt total worsen (next section).  At 1K
the post-prompt total goes 15.4 -> 15.6 s and decode 31.59 -> 26.38 tok/s; at
32K it goes 22.6 -> 28.8 s and 14.68 -> 11.86 tok/s.  This is a
responsiveness change paid for with throughput and total time, not an
all-round speedup.  The previous synchronous VRAM/RAM boundary is therefore
the default, and `--defer-prompt-refill` opts in when the first-token delay
matters more than throughput.

The baseline boundary split was 1.771 s VRAM + 5.413 s RAM for 1K and 1.154 s
VRAM + 3.739 s RAM for 32K.  The 256-token runs (three before and three after
each) gave similar first-token and second-gap values (1K before median
15.073 s / 0.636 s, after 7.566 s / 0.080 s; 32K before 42.143 s / 0.812 s,
after 36.095 s / 0.386 s).

### 256 tokens after 1K and 32K

Both binaries generated a fixed 256 tokens with `--ignore-eos`; the first
token is produced by prompt processing, so 255 decode steps are timed.  The
window hit rate is VRAM hits over the 255 decode steps, and decode throughput
is 255 / decode time.  Decode time includes the per-token refill slices but
not model load, prompt reading or the post-answer drain.  The 1K and 32K
answers were token-for-token identical before and after (all 256 token IDs
and the generated text matched).  Both rows are medians of three before and
three after runs.

| Prompt | Answer hit before | Answer hit after | Decode tok/s before | Decode tok/s after |
| --- | ---: | ---: | ---: | ---: |
| 1K, 5,500 slots | 90.25% | 88.64% | 31.59 | 26.38 |
| 32K, 1,000 slots | 50.84% | 50.76% | 14.68 | 11.86 |

The 32K hit rate is for a 1,000-slot cache (about 7% of the experts).  With
one 32,768-token chunk, 4,000 and 5,500 slots did not fit in VRAM; 5,500 did
not fit with 8,192-token chunks either, and 4,000 with 8,192-token chunks fit
but read the prompt in 72.3 s and produced EOG immediately.  The 1,000-slot
single-chunk setting is therefore the primary long-context result and is not
directly comparable to the 11.5 GiB simulator capacity.  The 32K decode rate
is 19.2% lower than before (the 1K rate is 16.5% lower), while the 32K hit
rate is essentially unchanged and the 1K hit rate is 1.6 points lower.  This
is consistent with RAM prefetch and VRAM refill work that used to block the
first token now running around decode; the 32K after-answer drain also varied
with how much RAM was resident when the answer ended.  The 32K 256-token
post-prompt total (boundary plus decode before vs decode plus drain after)
was 22.6 s vs 28.8 s median (range 23.5-29.3 s after), and the 1K total was
15.4 s vs 15.6 s median (range 15.0-15.9 s after).  A 256-token answer can
therefore end later even though its first token is about 6 s earlier at 32K
and 7.5 s earlier at 1K.  A background copy worker was not added, so the
refill runs on the model's compute stream.

The after-answer drain shows the remaining copies continuing after short
answers.  With `--n-gen 2`, the 1K runs loaded 2,378 queued VRAM targets (3
more were skipped as stale) and 4,198-4,205 RAM experts and drained for
7.433-7.633 s (median 7.605 s); the 32K runs loaded 816 VRAM targets (6
skipped) and 2,786-2,951 RAM experts and drained for 5.034-5.267 s (median
5.044 s).  With 256 tokens the 1K runs loaded 342 VRAM targets (188 skipped)
and 4,635-5,384 RAM experts (median 4,806) and drained for 5.845-6.212 s
(median 5.909 s); the 32K runs loaded 295 VRAM targets (8 skipped) and
2,387-7,287 RAM experts and drained for 3.224-7.821 s (median 7.287 s).  Some
target experts became resident through decode's own
on-demand loads, and the stale-target check can drop targets that no longer
beat the current resident, so the prefetch's own loaded count can be below
the initial missing count.  The 32K drain spread follows how much RAM was
resident at the end.  Total command wall time includes this drain; TTFT,
second-token gap and decode throughput do not.

### Prompt-count rule comparison

A simulator comparison counted a long prompt as at most 32 tokens (`cap 32`)
or counted only its last 32 tokens (`window 32`).  On all 300 recorded
conversations at 11.5 GiB VRAM / 16 GiB RAM, score policy, four moves per token
and prompt decay it gave:

| Rule | Answer hit | 256 after 30K+ prompt | 2,000 after 30K+ prompt | Moves / answer token |
| --- | ---: | ---: | ---: | ---: |
| Current prompt-decay rule | 92.04% | 87.69% | 92.97% | 6.80 |
| Prompt cap 32 tokens | 92.15% | 87.61% | 93.18% | 6.79 |
| Last-32-token window | 91.44% | 82.69% | 91.65% | 6.82 |

The 32-token mass cap improved overall and 2,000-token hit rates slightly
(0.11 and 0.20 points) but the first 256 answer tokens after the 100 long
prompts (30K+ tokens) were 0.08 points lower (paired bootstrap 95% CI -0.14 to
-0.03 points, 46 wins and 53 losses across the 100 records).  It was not added
to the engine; the engine keeps the current prompt-decay counting rule.  The
last-32-token window was much worse.

### Implementation notes

- `src/nano_moe.rs`: the prompt batch stays in expert id order; the deferred
  boundary and refill wrappers are added here.
- `src/warehouse.rs`: the deferred refill queue, bounded `prompt_refill_step`,
  final drain, the recheck that drops a VRAM target which no longer beats the
  current victim.  The refill uses the existing RAM staging buffer and
  warehouse allocation path; no new worker thread is involved.
- `src/bin/nano_run.rs`: the ordinary GPU-only path emits the first token
  before the boundary, runs the refill slices around decode, drains after the
  answer, and reports `first_token`, `second_token_gap`, the answer-window hit
  total and the refill drain time.  `--hit-timeline` now works for `generate`
  as well as `eval-tokens`.

### Limits

- The engine has no Atomic-style prompt-buffer slot loan; the handoff is the
  post-prompt VRAM/RAM replan.  Short follow-up buffer sizing has no separate
  counterpart.
- Only the non-MTP GPU-only generation path uses the handoff.  MTP drafting and
  CPU-expert paths still run the synchronous boundary; MTP drafting is outside
  this change's scope.
- The per-token refill runs on the same thread and waits for its bounded slice.
  A true background upload worker (with its own staging and publication) was
  not added.  The lower decode rate is consistent with the RAM copies
  continuing around and after decode.
- For a 256-token answer the post-prompt total at 32K can be larger than
  before (median 28.8 s vs 22.6 s) even though the first token is about 6 s
  earlier; at 1K the total was 15.4 s before and 15.6 s after median, with
  the first token 7.5 s earlier.  The deferred work is paid during decode
  and the after-answer drain; it is not hidden by another thread.
- The deferred refill has no separate memory-pressure pause.  The existing
  token-boundary pressure handler can evict RAM experts while the answer is
  decoded, and the after-answer refill may then load them again.  The 3.2-7.8
  s drain spread at 32K coincides with loading 2,387-7,287 RAM experts.
- A hybrid that performed the post-prompt VRAM placement before the first
  token was measured at 1K.  It gave a first token of 10.3-10.6 s, a
  second-token gap of 0.75-0.82 s (the before gap is 0.62 s), and an
  after-answer RAM drain of 9.6-9.7 s; it was not kept because the early
  placement changed RAM residency and made the second-token pause and the
  total drain worse.
- A RAM-target guard that skipped a queued RAM target whenever it would evict
  a hotter resident was tested on the fully deferred path.  At 1K it skipped
  about 6,250 targets and changed the drain from 7.43-7.63 s to 9.29-9.56 s
  while loading 4,117-4,223 RAM experts (4,198-4,205 without it); at 32K one
  run drained in 6.85 s with the guard vs 5.04-5.27 s without it.  The
  guard scans the resident set for each skipped target, and that cost
  dominated, so it was removed.
- The VRAM stale-target check uses a strict comparison and does not apply the
  1.15x prompt-boundary margin.  Under `ReplacePolicy::Lru` the check compares
  `last_use`; a prompt-time target is usually older than a decode-time
  resident, so the deferred refill is effectively off for LRU.
- The prompt-order sort improved hit rate and decode speed in the A/B runs
  but changed answers on two longer language prompts (see the experiment
  section).  It remains a possible follow-up only with an answer-preserving
  way to keep the post-prompt favourites resident.
- The prompt batch order is unchanged, so prompt arithmetic matches the
  previous path.  Without the rejected prompt-order sort, the boundary has
  more missing VRAM targets (2,503 at 1K and 915 at 32K in the A/B runs) and
  the deferred refill must load more of them during decode.  This is a cost of
  keeping answers unchanged.
- The 32K primary run uses 1,000 slots because larger caches did not fit with
  the single-chunk prompt scratch.  The long-prompt hit rate is therefore much
  lower than the simulator's 11.5 GiB result and is a capacity comparison, not
  a rule comparison.
- Answer equality was checked on the 1K and 32K prompts and the Korean and
  English question prompts; it is not an exhaustive test of every near-tie.
- Startup variance remains (9.3-10.8 s for the 8K read) and is not a queue
  ordering effect in these runs.
- The simulator cap/window comparison covers the recorded 30K+ and short
  prompts in this dataset; it has no 512- or 4,096-token conversation bucket.
  The paired interval uses 100 long records and is not a general workload
  guarantee.

### Completion criteria

| Criterion | Result |
| --- | --- |
| Fresh-start 8K read distribution before and after | **Conditional item not triggered; queue order unchanged:** 20 fresh starts spanned 9.297-10.779 s (median 10.346 s, mean 10.168 s); no clean two-cluster split was found, and the compute/router/copy queue creation order was already fixed, so no queue change or after distribution was required. |
| First token and second-token pause at 1K and 32K, before and after | **Met:** 1K 15.083 -> 7.818 s first token and 0.616 -> 0.078 s second gap; 32K 41.042 -> 36.661 s first token and 0.852 -> 0.214 s second gap (after is median of three). |
| 256 tokens after 32K: hit rate and tok/s | **Met as a measurement, with a tradeoff:** 50.84% -> 50.76% answer-window VRAM hit and 14.68 -> 11.86 decode tok/s at 1,000 slots; the 1K hit went 90.25% -> 88.64% and 31.59 -> 26.38 tok/s.  All four values are medians of three runs.  Answers were identical, but the post-prompt total rose from 22.6 to 28.8 s median at 32K and from 15.4 to 15.6 s at 1K.  The simulator comparison is in the table above. |
| Answers stay the same | **Met on the checked prompts:** 1K and 32K 256-token runs matched all token IDs and generated text before and after, and the `--n-gen 2` runs also matched; the 305-token Korean `ko-06` and 345-token English `en-05` prompts matched the before binary token for token. |

## Learning PCIe share per missed-expert count

### Result

An experimental `--pcie-miss` mode was added to the CPU/GPU expert overlap
path.  It learns one of four PCIe shares (0, 1/3, 2/3 and all) for each
number of missed experts instead of adapting one global share.  It was not
made the default.  The ordinary `--cpu-experts` path still uses the single
adaptive share.

The experiment made the 76-token `code-01` replay 5.95% faster at 3,000 slots
and 4.41% faster at 5,000 slots, but it did not meet the answer requirement.
At 3,000 slots the old and new logits disagree at argmax position 47, and the
256-token Korean `ko-06` answer changes (the old answer says `... 상징적인
음식이다`, the new one says `... 상징이다`).  The current engine already has
this share-dependent difference with fixed shares: fixed 0% and fixed 100%
also produce different logits at 3,000 slots, and small differences at 5,000
slots.  Repeating the same fixed share gives byte-identical logits, so this is
not run-to-run nondeterminism; it is a share-dependent numerical difference
whose exact source was not isolated.  Because answers must stay the same, the
per-miss mode is opt-in and experimental and the default is unchanged.

The gain is also about what the fixed 0% share already gives.  At 3,000 slots
the new mode's median replay time was 2.452 s against 2.434 s for fixed 0%,
and at 5,000 slots it was 1.654 s against 1.665 s.  The old adaptive method
settled at 100% PCIe and was slower.  With another program using half the CPU,
both modes were forced to the all-PCIe override and the difference disappeared.

### Tok/s

All replay measurements used the 76-token `code-01` token list, `--warmup`,
`--cpu-experts --cpu-threads 11 --cpu-kernel avx2 --ram-experts-gib 16`, no
`--timing`, and the same model.  Old is the default adaptive controller; new
is `--pcie-miss`.  The seconds are the binary's measured replay time (model
load and warm-up are outside it); values are medians of three runs, with the
range in parentheses.

| Case | Old adaptive | New per-miss | Change |
| --- | ---: | ---: | ---: |
| 3,000 slots | 29.25 tok/s (2.598 s, 2.596-2.615) | 31.00 tok/s (2.452 s, 2.451-2.523) | +5.95% |
| 5,000 slots | 44.01 tok/s (1.727 s, 1.726-1.744) | 45.95 tok/s (1.654 s, 1.652-1.661) | +4.41% |
| 5,000 slots, half CPU busy | 42.79 tok/s (1.776 s, 1.764-1.786) | 42.72 tok/s (1.779 s, 1.765-1.784) | -0.17% |

The half-CPU case kept 12 of the machine's 24 logical CPUs busy (CPU 0-11,
the same CPUs used by the 11-worker pool).  Every run reported CPU contention
and used the all-PCIe override.  Fixed-share baselines, measured once each:

| Slots | Fixed 0% | Fixed 100% | New per-miss | Old adaptive |
| ---: | ---: | ---: | ---: | ---: |
| 3,000 | 31.22 tok/s (2.434 s) | 29.42 tok/s (2.583 s) | 31.00 tok/s (2.452 s) | 29.25 tok/s (2.598 s) |
| 5,000 | 45.65 tok/s (1.665 s) | 44.06 tok/s (1.725 s) | 45.95 tok/s (1.654 s) | 44.01 tok/s (1.727 s) |

### Learned share table

One 3,000-slot run is shown.  Times are the mean milliseconds between two
successive existing router-wait meeting points; `n` is the number of timed
samples for that candidate.  Misses 9 and 10 did not reach four samples per
candidate, so their chosen 33.3% is only the initial value, not a learned
choice.  There were also 512 layer occurrences with zero misses; they have no
share decision and are not in the table.

| Missed | Layers | Chosen | Chosen mean | 0% mean (n) | 33% mean (n) | 67% mean (n) | 100% mean (n) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 460 | 100.0% | 0.749 ms | 1.364 ms (8) | 1.421 ms (6) | 1.205 ms (9) | 0.749 ms (425) |
| 2 | 345 | 100.0% | 1.031 ms | 1.644 ms (7) | 1.419 ms (7) | 1.362 ms (8) | 1.031 ms (308) |
| 3 | 243 | 100.0% | 1.287 ms | 1.562 ms (6) | 1.745 ms (6) | 1.426 ms (13) | 1.287 ms (203) |
| 4 | 187 | 100.0% | 1.522 ms | 1.750 ms (6) | 1.744 ms (5) | 1.508 ms (6) | 1.522 ms (163) |
| 5 | 135 | 33.3% | 1.612 ms | 1.745 ms (5) | 1.612 ms (110) | 1.663 ms (6) | 1.736 ms (5) |
| 6 | 102 | 33.3% | 1.602 ms | 1.610 ms (5) | 1.602 ms (36) | 1.607 ms (53) | 2.009 ms (5) |
| 7 | 85 | 0.0% | 1.667 ms | 1.667 ms (66) | 1.749 ms (4) | 1.862 ms (5) | 1.997 ms (5) |
| 8 | 45 | 0.0% | 1.724 ms | 1.724 ms (20) | 1.722 ms (13) | 1.725 ms (5) | 2.335 ms (4) |
| 9 | 12 | 33.3% (initial) | 1.707 ms | 1.452 ms (3) | 1.707 ms (3) | 1.865 ms (3) | 2.341 ms (3) |
| 10 | 2 | 33.3% (initial) | 1.756 ms | 1.742 ms (1) | 1.756 ms (1) | - | - |

The table is representative, not stable.  The three 3,000-slot runs ended at
layer-weighted chosen shares of 81.6%, 87.9% and 94.8%.  Non-chosen candidates
receive only the initial screening and occasional exploration samples (4-13
in the table), while the chosen candidate receives hundreds, so the 3% switch
can react to early noise.

### How the experiment works

- `src/nano/expert/pcie.rs`: `PcieShareController::new_per_miss` keeps one
  bucket per missed-expert count.  Each bucket tries the four candidates
  interleaved for four samples each, then keeps the current choice and tries
  one other candidate every 32 eligible bucket layers.  A sample is clamped
  to 0.5x-2x of the candidate's running mean before the mean is updated.  The
  chosen candidate changes only when another candidate's mean is below 0.97
  of the current mean and every candidate has at least four samples.
- `src/nano_moe.rs`: after the existing router-wait meeting point, the host
  closes the previous layer's timing window with `Instant::now()` and starts
  a new one.  There is no new stream synchronization or GPU event.  The last
  layer of each token is dropped so the next token's selection and request
  wait are not counted.  Contended, frozen-placement and post-contention
  recovery layers are excluded from the samples.  The old CPU-late feedback
  is disabled in this mode.
- `src/bin/nano_run.rs`: `--pcie-miss` selects the mode and prints the
  `[pcie-miss]` rows.  It cannot be combined with `--pcie-share`.  The
  experimental mode is not the default because it can change greedy answers
  on the current expert paths.

### Answers

- 3,000-slot 76-token logits: old adaptive versus new per-miss has one
  argmax mismatch at position 47; max absolute difference 2.43 and mean
  absolute difference 0.051.
- 3,000-slot `ko-06`, 256 tokens: old `... 상징적인 음식이다`; new `...
  상징이다` (the first differing token is at position 19).
- 5,000-slot `ko-06`, 256 tokens: old says `... 반찬을 넘어 한국의
  식문화와 공동체 생활을 보여주는 상징이다`; new says `... 반찬이 아니라
  한국의 식문화와 공동체 생활을 보여주는 상징이다`.
- Fixed 0% versus fixed 100% at 3,000 slots: max absolute logit difference
  2.75 and one argmax mismatch (position 47).  At 5,000 slots the maximum is
  0.276 with no argmax mismatch over the 76 replay positions.
- Two 5,000-slot fixed-0% runs produced byte-identical logits (same SHA-256).
  `nano_moe_check all` passes the Q8_K quantizer check and the 408,576-output
  expert bitwise check; the router-weight comparison still has the known GPU
  `expf` difference.

### Limits

- The timing window runs from one router wait to the next, so it includes the
  next layer's shortcut and router work.  The absolute means are therefore not
  pure layer times, and part of a candidate's difference can come from the
  following layer rather than from the PCIe split.
- The first sample of a candidate becomes its initial running mean without
  clamping.  An outlier on that sample biases the mean that later 0.5x-2x
  clamping measures against.
- Only running means and sample counts are stored; per-candidate standard
  deviations were not recorded.  The three-run spread of the final weighted
  share is the available indication of stability.
- The share-dependent answer difference was not isolated to an arithmetic
  stage.  A same-share rerun is deterministic and the isolated quantizer and
  expert checks pass, so it is not treated as a race, but the CPU expert
  computation, quantization path and accumulation order were not separated.
  The per-miss mode must not be enabled for production until that parity is
  understood.

### Checks

- `cargo test --release`: **121 passed, 0 failed, 2 ignored**.
- `cargo test --release --no-default-features --lib`: **84 passed**.
- `cargo build --release --bins`: succeeds.
- The full suite includes 21 PCIe controller tests, 5 of them for the
  per-missed-count screening, 3% switch, outlier clamp, exploration and
  contention exclusion rules.

## Single-token sparse attention and output head bounds

### Result

The single-token decode path was profiled before changing any kernel.  At
5,723 actual expert slots the sparse-attention core took 0.189 ms/token and the
output projection took 0.645 ms/token.  Against the 16.566 ms unprofiled replay
token, those are 1.1% and 3.9%.  The sparse kernel is below the 2% threshold
and was left unchanged.  The output head was evaluated with a two-stage read
and was not adopted: with a 2-bit-value copy and the specified eight-bin upper
bounds, no word could be proven unpickable.  In 512 measured hidden states all
262,144 words survived the implementable certificate.  Even an oracle that
already knew the exact maximum would still have to recompute 94.6-99.9% of the
vocabulary, so it would not avoid the exact output read.  The 100,000-token
check was not run, the sample is below the 1,000-5,000 hidden states targeted
for this measurement, and no GPU copy or two-stage kernel was implemented.

The percentages below use the 16.566 ms unprofiled token as the denominator;
against the 13.854 ms GPU-group total the sparse core and output shares would
be 1.4% and 4.7%.

### Single-token profile

The profile was measured with `--gpu-profile` on the 256-token English replay
at 5,767 requested slots (5,723 actual).  The profiler starts after 8 tokens.
`--gpu-profile` reports event groups, not per-kernel hardware times:
`rocprofv3` is not installed on this PC.  The table below is the top-only view;
the nested spans described below were added for this measurement.

| Group | ms/token |
| --- | ---: |
| `gdp_attention` | 3.844 |
| `moe_expert_up` | 1.806 |
| `moe_expert_down` | 1.369 |
| `sparse_attention` (all 8 layers) | 1.136 |
| `moe_shared_expert` | 1.117 |
| `head_logits` | 0.645 |
| `dense_ffn` | 0.597 |
| remaining groups | 3.340 |
| **GPU groups total** | **13.854** |

The profile wall was 19.673 ms/token with 5.819 ms of host gap, which is why
the profile wall is not used as a speed number.  The unprofiled 256-token
replay at 5,767 requested slots was 4.241/4.226/4.267 s in three runs
(16.566 ms/token median, 60.36 tok/s); those runs had 5,767/5,735/5,727 actual
slots.  The profile runs are slightly lower in slots and are not part of the
throughput value.  After adding the nested spans (off by default), the same
three-run check was 4.244/4.203/5.700 s (median 4.244 s, 60.32 tok/s); the last
run was an outlier on the shared PC, and no speed change is claimed or needed
because no decode kernel was changed.

Nested `--gpu-profile` spans split the two candidate groups.  They add event
pairs and raise the profile wall to 24.863 ms, so the nested numbers are only
for attribution inside the groups, not for overall timing.

| Nested span | ms/token | Note |
| --- | ---: | --- |
| `sparse_proj` | 0.652 | q, k, v and indexer-k projections; indexer-k norm |
| `sparse_out` | 0.276 | sparse output projection |
| `sparse_cache` | 0.070 | KV cache append |
| `sparse_select` | 0.063 | top-k, prefilter and dense-index fill |
| `sparse_attn_core` | 0.189 | `nano_sparse_attention_f32` only |
| `sparse_indexer` | - | not active at 256 tokens |
| `output_logits` | 0.645 | IQ4_XS output projection |
| `argmax` | - | too small to appear in the printed group list |

The suggested sparse score/V split applies to `sparse_attn_core`, whose
0.189 ms/token is 1.1% of the token; even removing it entirely would be under
the 2% threshold.  The whole `sparse_attention` group is 1.136 ms (6.9% of the
token), but its projections, output, cache and selection are already separate
matrix kernels or outside the suggested split; only the core is the split
target.  The output projection is the only candidate above 2%.

### Two-stage output head measurement

`output.weight` is IQ4_XS with shape 3072 x 262144 and occupies 427,819,008
bytes (408 MiB).  A two-bit-value copy was made in the existing Q2_0 layout
(2-bit values with one f16 scale per 64 weights, 18 bytes per 64 weights):
226,492,416 bytes (216 MiB).  Eight f32 bin norms per word add 8,388,608 bytes
(8 MiB).  The copy plus bounds is 234,881,024 bytes (224 MiB, 54.9% of the
output weights), or 112.6 expert slots at the measured 2,086,228 bytes/slot
(11.205 GiB / 5,767 slots).

The copy residual was measured over the full 262,144-word matrix.  Weight RMS
is 0.016408 (first 4,096 rows); the Q2_0 residual RMS over the full matrix is
0.006637 (0.404x the weight RMS).  The per-word residual L2 norm is 0.1918
minimum, 0.3644 mean and 0.6634 maximum.  This is close to the best a
four-level scalar quantizer can do on Gaussian weights: Lloyd-Max on N(0,1)
has RMSE 0.3430 sigma, so an ideal 2-bit copy would still leave a
0.343-sigma residual.  The copy format is therefore not the limiting part of
the negative result.

For each word `j` and bin `b` of 384 columns, let `r[j,b]` be the difference
between the original and copy weights and `x[b]` the input values in that bin.
The certificate used is

`B[j] = sum_b ||r[j,b]||_2 * ||x[b]||_2`

with the input values being the Q8_1-dequantized activations that the output
kernel actually uses.  The bin norms were left unrounded (the most favourable
case).  Rounding each bin norm up to an integer as the text literally says
would make `B` about 287-503 on the first four English tokens, versus 19-31
minimum and 37-59 mean here, and would not prune anything either.

The measurement used 512 hidden states from actual `eval-tokens` runs: the
256-token English replay, the first 128 tokens of a Korean question/answer
sequence, and the first 128 tokens of a code sequence, with the exact logits
from the same runs.  That is 134,217,728 word scores.  There were zero bound
violations, with maximum absolute error 7.8569 and maximum `|error| / B`
0.1828.  The approximate logits were computed offline with the copy weights
and the same Q8_1 input; the exact side was the model's IQ4_XS output run.

The implementable certificate compares each word with the approximate
top word's lower bound, `approx_top - B_top`.  The minimum of
`upper[j] - (approx_top - B_top)` was +16.466 over the three languages
(+17.996 English, +39.641 Korean, +16.466 code) and the mean was +43.710 to
+57.794.  No word was pruned on any of the 512 states.

If the exact maximum were already known, the oracle count of words with
`approx[j] + B[j] >= max` is:

| Case | Greedy survivors | Min-p survivors |
| --- | ---: | ---: |
| English, 256 tokens | 251,548.94 (95.96%) | 258,823.97 (98.74%) |
| Korean, 128 tokens | 261,912.27 (99.91%) | 262,135.27 (99.997%) |
| Code, 128 tokens | 247,886.20 (94.56%) | 257,693.54 (98.31%) |

Min-p uses the model's default `temperature = 1.0`, `min_p = 0.005`,
`top_p = 1.0`, `top_k = 0`, so its logit threshold is `max - 5.298`.  Even this
oracle, which needs the exact maximum to begin with, leaves 94.6-99.9% of the
vocabulary for exact recomputation; obtaining the maximum requires scoring
those words anyway.

The bound is large compared with the logits.  Per-token minimum `B` ranged
from 16.08 to 31.44 across the sample; the per-word mean was typically 40-60
and the largest bounds were about 107.  The top-1/top-2 gap averaged 3.0-4.4
with a maximum of 19.37, and the approximate logit range averaged 27.3-33.5.
The actual error never approached `B`: the maximum ratio was 0.1828.  The
eight-bin Cauchy bound is about five times the largest error seen and roughly
`||r|| * ||x||`; splitting the residual into more bins does not reduce its
expected sum for a spread-out input.  This is why no word can be discarded.

The 100,000-token check was not run.  The sample is 512 hidden states and
134,217,728 word scores.  With zero words pruned, two-stage selection would
recompute every word and return the full computation's result by construction,
but that is a vacuous identity, not a 100,000-token measurement.  No GPU copy
or two-stage kernel was implemented, so copy-construction cost and real kernel
times after adoption are not measured; the kernel times above are unchanged.

### Cost and hit rate

The copy and bounds are 224 MiB.  At the measured 5,000-slot and 5,767-slot
requests the model had 2.326 GiB and 0.961 GiB free VRAM, so the copy could fit
without reducing the requested slot count in those configurations.  If the
cache is filled to the VRAM limit, 224 MiB equals 112.6 slots.  Dropping 113
slots (5,000 to 4,887) on the same 256-token replay changed VRAM hits from
64,764/71,680 (90.35%) to 64,435/71,680 (89.89%), a loss of 0.46 percentage
points.  This is the expected displacement cost, not a measurement of an
implemented copy.

The copy is 54.9% of the output weights, so even perfect pruning could remove
at most 45.1% of the output read.  Applied to the 0.645 ms output projection
that is 0.291 ms/token, or 1.8% of the 16.566 ms token, before subtracting the
exact recomputation of survivors and the bounds kernel.  With no word pruned,
the output path would read the copy and then the original for every word
(632 MiB instead of 408 MiB, 1.55x) and runs two kernels, so it would be slower.
The experiment was therefore not adopted and no output kernel was changed.

### Completion criteria

| Criterion | Result |
| --- | --- |
| Kernel times before and after, and overall tok/s | **Not met as a speedup:** no decode kernel was changed.  The sparse core was 0.189 ms and skipped as below 2%; the output projection was 0.645 ms and evaluated but rejected.  The 256-token unprofiled median was 4.241 s (60.36 tok/s) before and 4.244 s (60.32 tok/s) after adding the profiling spans; no gain is claimed. |
| Output head selected words match full computation on 100,000 tokens, with 0 bound violations | **Not met (100,000-token check not run):** 512 hidden states and 134,217,728 word scores had 0 bound violations, with maximum `|error| / B` 0.1828.  The implementable bound pruned no word, so a two-stage path would recompute all words and match by construction, but no two-stage kernel was implemented and this is not a 100,000-token measurement. |
| Answers are bitwise the same | **Met for the compared scope:** only profiling spans changed; a 16-token eval with and without `--gpu-profile` produced identical SWIKLOG1 SHA-256.  No answer path or decode kernel changed, and the rejected two-stage path was not implemented. |

### Limits

- Only 512 hidden states were measured; the 100,000-token criterion was not
  executed.  The states are one English sequence (256 tokens), one Korean
  sequence (128) and one code sequence (128), not 512 independent samples.
- The approximate scores were produced offline in f32 from Q2_0 copy weights
  and Q8_1-dequantized input, not by a new GPU kernel.  Kernel rounding was not
  part of the bound measurement; the observed error margin was over 5x, but a
  production certificate would need an explicit f32 rounding term.
- The bound uses exact L2 bin norms, not the literal integer ceiling; the
  integer-ceiling variant is larger and cannot prune more.
- The copy was not built on the GPU, and its startup construction cost and
  memory allocation order were not measured.
- The hit-rate number is a slot-displacement estimate.  It assumes the copy is
  charged against expert slots, while the measured requests actually had enough
  free VRAM to hold it without displacement.
- The profile groups are event spans, not per-kernel DRAM counters.  Nested
  spans raise the profiled wall and are used only for within-group attribution.
- The sparse indexer was inactive at 256 tokens; the nested indexer span will
  only appear at contexts above its top-k threshold.

### Checks

- `cargo test --release`: **150 passed, 0 failed, 2 ignored**.
- `cargo test --release --no-default-features --lib`: **113 passed**.
- `cargo build --release --bins`: succeeds.
- The new profiling spans only execute when `--gpu-profile` is enabled; the
  ordinary decode path is unchanged.  A pair of 16-token eval runs with and
  without `--gpu-profile` produced identical logits; this bitwise answer
  comparison covers 16 tokens, not the full replay sequences.
- The output-head bound measurement had 0 violations in 134,217,728 word
  scores; the largest `|exact - approx| / bound` ratio was 0.1828.

## Online per-layer VRAM slot rebalancing

`nano_run generate --slot-rebalance`, `nano_run eval-tokens --slot-rebalance`
and `swik serve --slot-rebalance` opt into moving whole VRAM expert slots
between MoE layers while a model answers.  The total expert VRAM stays at the
load-time 5,767 slots (11.205 GiB, B = 12,031,672,320 bytes) and the number of
slots per layer changes.  The option is off by default.

### Result

Three questions, three interleaved runs each for base, off and on, 5,767
slots, 18.0 GiB RAM, 512 generated tokens with `--ignore-eos`, no counts warm
start and no MTP.  The base runs use the release binary at 88698a8; off and
on use the same final release binary.  Runs were interleaved and the order
alternated; times are medians of three.  Answer-window counters come from
`[decode-warehouse]`, not the prompt-inclusive final warehouse totals.

| Question | Base (s) | Off (s) | On (s) | Change on-off | Answer hit off/on | Answer loads off/on | Answer H2D off/on (GiB) | Answer D2H off/on (GiB) | H2D+D2H sum change (GiB, %) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Korean (ko-03) | 4.821 | 4.748 | 4.671 | -1.62% | 92.42% / 92.89% | 10840 / 10173 (-6.15%) | 19.529 / 18.205 | 6.280 / 6.299 | -1.305 (-5.1%) |
| Code (code-03) | 4.183 | 4.187 | 4.207 | +0.48% | 95.62% / 95.65% | 6267 / 6221 (-0.73%) | 11.723 / 11.609 | 3.793 / 3.983 | +0.076 (+0.5%) |
| English (en-03) | 4.854 | 4.866 | 4.797 | -1.42% | 91.78% / 92.21% | 11756 / 11140 (-5.24%) | 21.618 / 20.462 | 6.483 / 6.566 | -1.073 (-3.8%) |

Individual decode times (s, same order as the runs): ko-03 base 4.821/4.973/4.758 off 4.808/4.748/4.747 on 4.675/4.671/4.671; code-03 base 4.183/4.178/4.185 off 4.178/4.187/4.191 on 4.207/4.211/4.198; en-03 base 4.960/4.854/4.854 off 4.883/4.866/4.849 on 4.796/4.797/4.800.  The
median changes are small: Korean and English are faster, code is slightly
slower.  Run noise is visible: the off medians differ from base by
-1.51% / +0.10% / +0.25% even though all nine base/off runs have identical
full warehouse statistics and identical answer-window counter lines.

Decode time changed by -1.62% / +0.48% / -1.42%
(Korean / code / English; positive is slower), while answer-window expert
loads changed by
-6.15% / -0.73% / -5.24%.
The generated token sequences and their SHA-256 were identical for every
off/on pair and all 27 final base/off/on runs (short SHA-256: `ko-03`
`adbc2614956e892a`, `code-03` `3df101db42d3cd69`, `en-03`
`63be40ee15fc9e85`).
Answer-window SSD reads were zero in both
modes.  Online slot moves themselves add no D2H; the answer-window D2H rose
in all three questions (see the table), which is consistent with the changed
placement changing later promotion victims.  The sum of answer-window H2D
and D2H changed by -1.305 (-5.1%) / +0.076 (+0.5%) / -1.073 (-3.8%) GiB (negative means less).

The per-step latency numbers and checkpoint-step medians below were measured
at 286bc87, before the fail-closed follow-up.  The final base/off/on runs
above did not use the per-step latency flag; the follow-up adds only the
error-path check.  Slot move counts were the same in both binaries.

The option adds no wait for a copy: up to 24 whole slots move per pass and
the moves are spread over many tokens (the on runs moved
385/347/380 slots over 511 steps).  The
target recomputation at the 128 and 384 answer-token checkpoints runs on the
next GPU pass before its synchronization; the latency table shows the
checkpoint steps and the following steps separately.  Five of the six
following-step medians (steps 129 and 385) were 0.15-0.64 ms higher; the
option adds no extra GPU sync.  p99 host-visible forward time changed by
+0.202 / -0.051 / -0.416 ms
(positive means a longer tail).  The measurements show a small tail change
and a small average speed change, not a whole-token stall.

| Question | p50 off/on (ms) | p95 off/on (ms) | p99 off/on (ms) | Median max off/on (ms) | Step 128 off/on (ms) | Step 129 off/on (ms) | Step 384 off/on (ms) | Step 385 off/on (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Korean (ko-03) | 9.013 / 8.861 | 12.585 / 12.703 | 13.858 / 14.060 | 15.419 / 15.457 | 10.002 / 10.278 | 10.066 / 10.558 | 7.896 / 7.848 | 9.725 / 10.054 |
| Code (code-03) | 7.735 / 7.743 | 11.292 / 11.336 | 13.584 / 13.533 | 14.135 / 14.084 | 8.711 / 8.669 | 8.971 / 9.119 | 8.257 / 8.439 | 7.613 / 8.257 |
| English (en-03) | 9.303 / 9.087 | 12.699 / 12.720 | 15.336 / 14.920 | 18.023 / 17.920 | 7.819 / 7.908 | 9.681 / 9.971 | 7.428 / 7.263 | 10.436 / 10.145 |

`--decode-latency` measures each `forward_token` call's host-visible wall
time, prints the five slowest steps, and needs no GPU sync.  Step 128/384 is
the checkpoint step; step 129/385 is the first pass that applies the new
targets.  A few individual runs had a single outlier far above their p99:
the largest single-run maxima were 452 ms (off, code run 3) and
352 ms (on, English run 1).  The cause was not identified.  The table reports
per-run maxima as medians and uses p99 as the tail metric.

The per-byte ideal from the 300-conversation replay is not reached: this is
a same-stride implementation.  The replay's answer-token estimate for
same-stride slot lending with answer-only counts was 10.84% / 7.25% / 10.39%
miss-byte reduction (Korean / code / English), and an unconstrained
cross-stride slot allocation was 26.55% / 15.97% / 25.21%.  The measured
answer-window load reductions above are lower, especially for code.  The
replay is a miss-byte estimate on a different sample and metric from the
measured engine load counts; it is not a performance prediction for these
three questions, and the difference was not isolated.  A shared slot arena
for cross-stride bytes is future work.

### How it works

- Capacities at load are recorded.  Only layers with the same
  `slot_stride` form a group, and each group's total slots are conserved.
- Each expert has an answer-only `decode_count`.  Prompt selections and the
  existing `use_count`/decay counters still drive replacement but do not feed
  this count.
- At 128 answer tokens and every 256 after that (384, 640, ...), the target
  capacities are recomputed.  Every layer starts at `min(64, expert_count)`.
  Extra slots go one at a time to the layer whose next most-used expert has
  the largest answer count.  Inside a same-stride group every slot has the
  same byte cost, so this is the marginal benefit per byte.  Ties prefer the
  smaller current target.  The target computation is scheduled on the next
  GPU pass before its sync so its host work can overlap GPU work.
- A GPU pass records all layer observations and plans promotions before any
  slot move.  A donor is above its target and has no promotion in that pass.
  A receiver is below its target and has no free slot at pass start.  The
  donor gives a free slot first, otherwise its coldest resident with a RAM
  copy that the pass did not select.  Its table entry is cleared, its
  promotion flag is raised before receiver promotions, and the receiver's new
  empty slot is filled by its next promotion (the existing scratch-to-slot D2D
  path when available).  Up to 24 slots move per pass.  Online moves add no
  D2H and no SSD read.
- A conversation reset restores the load-time capacities.  It prefers free
  slots and RAM-copy victims; if a donor has neither at this boundary it may
  copy the coldest resident to RAM (D2H).  It then rebuilds every per-layer
  device table from slot ownership and synchronizes.  That also repairs table
  state after a failed promotion copy.  Decode never performs the boundary
  D2H.
- The option uses the existing GPU pass and `router_stream`; no new VRAM
  buffers or streaming kernels are added.  It is rejected with `--share-kv`,
  `--cpu-experts`, `--freeze-placement`, `--force-resident`,
  `--defer-prompt-refill`, `--timing`/`--timeline`, and (when first added)
  `--mtp-model`; the server rejects CPU-expert, frozen-placement and MTP
  combinations.  `nano_run` now accepts `--mtp-model`: verify passes
  rebalance too, and the accepted tokens of each verify batch count as
  answer steps.
- With the flag off, the per-layer observation/promotion order and the
  deferred-observation order are the same as the base.  In the final
  base/off/on check (three interleaved runs each; base is the release binary
  at commit 88698a8, off and on are the same final binary), all nine base/off
  runs had identical warehouse statistics and answer-window counter lines.
  Off medians differed from base by -1.51% / +0.10% / +0.25% (ko/code/en)
  despite those identical counters, showing the run-to-run noise; the decode
  comparison is in the result table.

### Measurement method

- Model: `NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf` on the RX 9070
  (`gfx1201`), 5,767 expert slots (11.205 GiB), 18.0 GiB RAM, context 2048,
  `--no-warm-start`, no counts file, no MTP, default replacement policy.
- Questions: `ko-03`, `code-03` and `en-03` from
  `benchmarks/expert_usage/questions.json` (prompt lengths 37, 95 and 39
  tokens).  Each run generated 512 tokens with `--ignore-eos`.
- Off/on use the same final release binary; base uses the release binary at
  commit 88698a8 (the parent `fix/nano-expert-promotion` branch).  All three
  modes ran three interleaved runs each and the order alternated.
- `--decode-latency` (new, generate only, non-MTP) measures each
  `forward_token` call, prints p50/p95/p99/max, the five slowest steps and
  steps 128/129/384/385, and does not synchronize the GPU.
  `--warehouse-status` prints the answer-window
  `[decode-warehouse]` counters used above.
- Replay estimate: the 300 final conversations in
  `benchmarks/expert_usage/records` (Korean 121, code 30, English 119) were
  replayed through the per-layer LRU proxy, observing answer tokens only.
  This is an estimate, not a GPU run.  Baseline answer miss bytes were
  40.429 MB/token (Korean), 51.126 (code) and 43.084 (English).  Ideal
  unconstrained slot allocation after 128 answer tokens reduced miss bytes by
  26.55% / 15.97% / 25.21%; same-stride, answer-only counts every 256 tokens
  reduced them by 10.84% / 7.25% / 10.39%.  Prompt-only counts were harmful
  for short prompts (Korean +14.2pp, code +51.8pp, English +29.5pp miss
  bytes), so prompt selections do not feed the new counter.

### Limits

- Same-stride only.  Exchanging bytes between different strides would need a
  shared slot arena or changed per-layer buffers; this PR keeps the existing
  per-layer slot buffers.  The global per-byte criterion is therefore only
  partially met.
- The real speed gain is small and question-dependent (see the decode table):
  English is slightly faster, Korean is close to run noise, and code has no
  gain.  This is not a step that reaches 5.000 ms/token: the `--force-resident`
  no-expert-copy bound was about 1.982 s for 256 tokens (7.7 ms/token), so
  compute and wait time remain the main work.
- Answers shorter than 128 tokens get no target update.  The 512-token
  `--ignore-eos` measurements are not a general answer-length distribution,
  and there is one question per language rather than the 300-conversation
  set.
- These runs used 18.0 GiB RAM and had zero answer-window SSD reads.  Long
  conversations with RAM eviction and SSD reads were not validated.
- The target uses cumulative answer selection counts, with no decay or
  hysteresis; a late topic shift is still weighted by all earlier answer
  tokens.  The 128/256 schedule, minimum 64 slots and budget 24 are fixed
  constants.
- `--moe-graph` is allowed with the option but was not measured here.
  `--slot-rebalance` rejects `--timing`/`--timeline`, so the latency flag
  above is the per-step measurement path.
- The latency numbers are host-visible `forward_token` wall times, not pure
  GPU kernel times.  The median max is shown; individual host or environment
  outliers can exceed it, and their cause was not identified.
- Restore may leave capacities unequal if no free/RAM-copy victim exists and
  RAM cannot be allocated; it logs residual counts.  A queued promotion, slot
  move or D2H whose stream synchronization fails is treated as an invalid
  model: the pass start, promotion wait and conversation restore refuse
  further work with an explicit error, because owner, RAM and table entries
  may include the unconfirmed copy.  A pass that returns any error while
  copies are pending is also marked invalid even if a later cleanup sync
  succeeds.  There is no in-request hot recovery; restart the process rather
  than relying on a weight reload alone.
- A temporary D2H is possible only at a conversation reset, when restore
  cannot find a free or RAM-copy victim.  It is not on the decode path.
- Full-run SSD reads include the prompt and were identical for off/on; the
  answer window had zero SSD reads in both modes.

### Checks

- `cargo check --all-targets`: pass.
- `cargo test --lib`: 204 passed, 2 ignored.  The slot tests include
  answer-only counters, same-stride donation, RAM-copy victim selection,
  restore without losing experts, restore residual handling, an injected
  copy-sync failure that keeps the first cause and refuses restore, and a
  live-GPU restore test that rebuilds per-layer tables and copies a RAM-less
  victim (skipped when no GPU is available).
- `cargo build --release --bin nano_run --bin swik`: pass.
- Final 27 base/off/on runs (three questions, three repeats each): answer
  token sequences and SHA-256 identical, answer-window SSD reads zero, and
  identical full warehouse statistics and answer-window counter lines for
  every base/off pair.  The earlier 18 off/on runs at 286bc87 also had
  identical answer sequences and zero answer-window SSD reads.
- `eval-tokens` 256-token off/on runs, with all tokens as answer and with
  `--prompt-tokens 64`, produced the same SWIKLOG1 SHA-256
  `8beaa06a3802256a8963c90cea4d5200e7de5c6453cd1f337ad6a87ec36150b9` in all
  four runs.  The rebalancing runs moved slots; the prompt-token runs also
  exercised the prompt boundary before answer counting started.  After the
  fail-closed copy-error check was added, a final 256-token off/on pair
  produced the same SHA again.
- A 549-token `eval-tokens` off/on run, taken from a generated sequence and
  crossing both the 128 and 384 answer-token target updates, produced the
  same SWIKLOG1 SHA-256
  `cb50d1df8e520c2da7ae9a5c64ea5fd36705557d8764696b0a84edaf49e8051b`.
- Live server smoke test (`swik serve --slot-rebalance`, 5,767 slots, 18.0 GiB
  RAM): the first 300-token request moved slots; the second request's
  `reset_state` restored 236 slots with `below_initial=0 above_initial=0`
  and completed without an error.
- `--slot-rebalance` validation rejects `--share-kv`, `--cpu-experts`,
  `--freeze-placement`, `--force-resident`, `--defer-prompt-refill`,
  `--timing`/`--timeline`, and `--mtp-model`; the server config rejects
  CPU-expert, frozen-placement and MTP combinations.
- The live-GPU restore test is skipped when no GPU is available; it ran on
  the RX 9070.  The server smoke test is a manual two-request run.

### Completion criteria

| Criterion | Result |
| --- | --- |
| Total expert VRAM fixed, slot count variable | **Met:** 5,767 slots / 11.205 GiB; same-stride group totals conserved; no new VRAM buffers. |
| Allocate to layers by actual-access benefit per byte | **Partially met:** marginal answer counts per whole slot within same-stride groups; cross-stride global ideal not implemented. |
| Start equal and reallocate from observed values | **Met in code and live tests:** answer-only counters, 128/256 schedule, same-stride targets; the server's second request restored 236 slots with zero residual and the live GPU restore test passed. |
| Reallocation must not make decode wait | **Met for slot moves; following-step cost measured:** moves are spread under budget 24 and add no copy wait or extra GPU sync; the target recomputation runs on the next pass before its sync and five of six step 129/385 medians were 0.15-0.64 ms higher; p99 changed by +0.202/-0.051/-0.416 ms. |
| Same answers | **Met:** generated token sequences and SHA-256 identical for each question's off/on runs; a 549-token eval crossing both target updates also matched; no kernel math change. |
| Default off | **Met:** off uses the base per-layer promotion/observation order; off warehouse counters matched base 88698a8 in the base/off/on check. |
| Measurable decode speedup | **Partially met:** median decode time changed by -1.62% / +0.48% / -1.42% (Korean / code / English; positive is slower); small and question-dependent. |

## MTP decoding

`nano_run generate --mtp-auto` and `swik serve --mtp-model` share one drafting
loop.  The target model decides every token; what follows only changes how many
of them one round confirms and what a round costs.

- Copies of repeated text grow up to 31 tokens per round while they are right.
- After an edit inside a copy, 3 matching tokens nearby restart it.
- An MTP draft whose last 5 tokens match earlier text continues with that text.
  Among matching occurrences, the extension prefers the occurrence with the
  best measured accepted-token rate, then more accepted tokens and more uses;
  ties go to the history, then the latest position.
- Up to 7 MTP tokens per round, chosen by measured acceptance and cost.
  Every draft position has its own acceptance table, and greedy and sampled
  decoding keep separate tables.  A position with little data is shrunk toward
  the pooled later-position estimate until it has observations of its own.
  The server keeps them, and the measured costs, for its next answer.
- That cost includes the experts a token is expected to miss.  Greedy
  verification drops uncertain last drafts that would need many copies;
  sampled verification keeps every draft it proposed, because its decision
  must not depend on the drawn tokens.
- Prompt hidden rows are collected across prefill chunks (`PromptHidden`) and
  the draft KV of all kept tokens, and of the prompt, is filled in one pass.
- After a round that copies text (a suffix draft or an MTP extension), its
  target rows are queued and appended to the MTP KV at the next MTP draft
  round, so a stretch of copy-only rounds does not rebuild the draft KV after
  every round.
- The rolling MTP KV defaults to 4096 tokens (`--mtp-kv`); prefill fills up to
  2048 recent prompt pairs by default (`--mtp-prefill`).
- SSD experts of drafted tokens are read while drafting.
- Missed experts of the first 4 verified tokens may stay in VRAM.
- Files that the prompt lists with line numbers are also copied without the
  numbers, and passages of the prompt in the escaped form of a JSON string, as
  tool calls write them.
- A draft step starts with the first 32,768 rows of the output head and
  escalates to 65,536, 131,072, or the whole head while more than 2% of the
  last 256 tokens lie outside the current tier.  A draft missing from the
  scored part only costs acceptance.
- Greedy verification keeps the target's argmax exact.  For sampled answers,
  all proposed drafts are verified, drafts use an independent random stream,
  and verification uses standard speculative rejection:
  accept a draft token `x` with probability `min(1, p(x)/q(x))`, and after a
  rejection draw the replacement from the normalized `max(p - q, 0)`.  The
  bonus token after all accepted drafts is drawn from the target `p`.  Greedy
  and sampled acceptance are logged and learned separately, including
  per-position counts.
- For sampled answers with min-p the GPU lists the tokens that may be drawn, so
  the 262,144 logits of a row are neither copied nor searched on the host.
- With `--pinned-ram` and a RAM budget that holds the experts VRAM lacks, the
  GPU runs all layers of a round without waiting for the host: it groups the
  router's picks and copies missed experts from RAM itself, beside its other
  work.  The host reads the picks after the round and moves frequent experts into
  VRAM.
- With `--mtp-cpu-share` (off by default), missed experts that are in RAM and
  would not stay in VRAM are divided between PCIe copies and the CPU so that
  both finish together.  The copy speed is measured at start-up and the CPU
  speed while running.  CPU and GPU expert results are not bitwise identical on
  every input, so greedy answers can differ from decoding without MTP.

### MTP improvement checks

All checks used the official IQ2_S model and the MXFP4 MTP file.

- Unit tests: `cargo test --lib` passed 204 tests with 2 ignored.  The sampled
  rejection test checks 200,000 draws against the target distribution.
- Greedy answers: 128 generated tokens matched no-draft for the code (`code-02`),
  English (`en-03`), and Korean (`ko-03`) questions.  `nano_run generate` used
  `--mtp-auto --n-gen 128 --ignore-eos --no-warm-start`; the same prompt and
  token budget without `--mtp-model` was the baseline.
- Decode time (`[generate] decode_time`) with MTP auto versus no draft:

| Question | No draft | MTP auto | Speedup |
| --- | ---: | ---: | ---: |
| code-02 | 7.723 s | 4.404 s | 1.75x |
| en-03 | 7.129 s | 4.336 s | 1.64x |
| ko-03 | 5.703 s | 4.071 s | 1.40x |

These are single runs on this PC; load and thermal state add noise.

- MTP KV window: a 3,606-token prompt and 512 generated tokens, fixed MTP width
  3, suffix drafting off, and 2048 prompt pairs prefilled into both windows:

| MTP KV | Rounds | Accepted | Emitted | Round time | Round tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 221 | 290/662 (43.8%) | 511 | 21.383 s | 23.898 |
| 4096 | 214 | 298/640 (46.6%) | 512 | 20.613 s | 24.838 |

The 4096 window was 3.6% faster in round time and had higher acceptance, so it
remains the default.  Round time includes drafting, verification, and draft-KV
refreshes.  This run filled the 2048 window partway through, while the 4096
window was not filled.
- `nano_mtp_check mxfp4`, `verify`, `observe`, `fresh`, and `heads` passed;
  `fresh` matched the target next token with margin 6.730.
- A seeded server request (temperature 1.0, min-p 0.005, 64 tokens) completed
  through the sampled MTP path and logged sampled acceptance separately
  (`35/54` drafts, positions 0:18/26, 1:7/11, 2:2/3, 3:1/2, 4:0/1) plus one
  suffix round (`2/7`).

## DFlash-2 decoding

`nano_run generate --dflash-model PATH` and
`swik serve --dflash-model PATH` use the single-line Nano DFlash-2 drafter in
`src/dflash.rs`.  The target verifies every token, so greedy answers are the
target's own argmax.  DFlash drafting is greedy-only; a sampled server request
uses MTP when MTP is the selected engine, otherwise ordinary decoding.

- The GGUF config reader understands both DFlash-2 shapes:
  Glimmer's `conv_kernel=2`/`selector_top_k=16` and Nano's
  `conv_kernel=4`, `conv_group=16`, `sliding_window=4096`,
  `rope_pattern=[true,true,true,true,false]`,
  `sliding_window_pattern=[true,true,true,true,false]`, and
  `selector_top_k=32`.  The last Nano layer attends without RoPE over the full
  context; the first four use the 4096 sliding window.  The target tap layers
  are `[1, 11, 20, 30, 40]` (normalized mixer inputs at 1/11/20/30 and the
  final norm at 40).
- If `dflash.mask_token_id` is absent, a 3072-wide Nano file uses token 999
  (the config value of both published Nano DFlash-2 models) and other files
  keep the Glimmer default 201818.
- A block `[anchor, mask x 15]` proposes up to 15 candidate tokens in one
  pass.  The rank-256 predecessor/successor selector walks the top-K
  candidates.  `WidthPolicy` uses each position's selector-score margin and
  expected expert misses: `go_on` chooses the verified length, then `keep`
  trims it once more.  Auto mode starts from a width of 7.  Because one
  DFlash block computes all rows in a fixed pass, its round block time is a
  fixed cost and an extra drafted token has zero marginal drafting cost; the
  policy records that block time separately (`block_s`) and sets the
  per-token draft cost to zero.  No draft tree is built for Nano.
- Prompt and verify taps are captured during the target forward pass.  Prompt
  taps are collected in prefill chunks and ingested into the DFlash KV cache;
  verify taps are captured for all candidates and only the committed prefix is
  ingested, overwriting the proposal block rows.  Large prompt chunks hold
  their F16 taps in host RAM (about 240 MiB / 251.7 MB for an 8192-token
  chunk).
- DFlash KV is allocated on the GPU for the target's token capacity
  (`5 * 2 * (max_tokens + 16) * 1024 * 4` bytes, about 1.25 GiB / 1.34 GB at a
  32768 context).
- `--no-mtp-suffix` also turns off the shared suffix shortcut for DFlash.
  `--dflash-draft N` fixes the width 1..15, `--dflash-auto` chooses it per
  round, and `--dflash-debug` prints one line per DFlash round.  The server
  keeps the learned `WidthPolicy` between answers for either drafter.
- Tested files: the converted TensorFold base `base-q8_0.gguf` and a local
  IQ2_S-fine-tuned `dflash2-nano-IQ2_S-q8_0.gguf`, both from the TensorFold
  DFlash-2 config.  The published Code variant
  (`sh0wie/NemoChonk-Nano-95B-A7B-DFlash2-Code`) has the same config values.
  A Q4_K-quantized file containing Q6_K tensors (`blk.2/4.attn_v`,
  `blk.2/4.ffn_down`) is rejected by the current GPU weight repacker; use the
  Q8_0/BF16 file or a Q4_K-only conversion.
- Both draft models may be passed.  The IQ2_S comparison below measured MTP
  faster on code, English, and Korean, so MTP is the default when both
  `--mtp-model` and `--dflash-model` are given; omit the MTP flag to use DFlash.

### DFlash-2 checks

All checks used the official IQ2_S target, the locally converted `q8_0`
DFlash-2 files, and `--expert-slots 1000`.

- `cargo test --lib`: 206 passed, 2 ignored.  `cargo check --all-targets` and
  the release builds of `nano_run`, `swik`, `nano_dflash_check`, and
  `nano_mtp_check` passed.
- `nano_dflash_check all` compared the generalized kernels with a CPU
  reference: Nano `h=3072, ck=4, cg=16` and Glimmer `h=6656, ck=2, cg=16`
  plain conv were bitwise equal; fused conv+residual+RMSNorm had
  `norm_rel_l2` 4.14e-7 and 4.16e-7; Top-K ids were exact for k=16, k=32, and
  the k=16 kernel wrapper.
- Greedy answers: 128 generated tokens matched no-draft for `code-02`,
  `en-03`, and `ko-03` with both DFlash (`--dflash-model ... --n-gen 128`) and
  MTP (`--mtp-model ... --mtp-auto --n-gen 128`).  The converted TensorFold
  base `base-q8_0.gguf` also matched no-draft on all three.
- Decode time (`[generate] decode_time`, single runs; `--n-gen 128
  --expert-slots 1000 --hit-timeline`, warm start on, suffix on).  The DFlash
  column used the IQ2_S-fine-tuned q8_0 file; the MTP column used `--mtp-auto`:

| Question | No draft | MTP auto | DFlash auto |
| --- | ---: | ---: | ---: |
| code-02 | 7.658 s | 4.445 s | 4.640 s |
| en-03 | 7.021 s | 4.271 s | 4.870 s |
| ko-03 | 5.637 s | 4.208 s | 4.871 s |

  MTP auto drafted/accepted 77/105, 55/89, and 49/104 in its own rounds;
  DFlash auto drafted/accepted 77/96, 52/85, and 33/99, and emitted 128, 112,
  and 124 tokens in its DFlash-only rounds (the rest came from suffix rounds
  where one was available).  Load, expert placement, and thermal state make
  these single-run numbers noisy; the relative order was the same in an
  earlier comparison where MTP also won all three prompts.
- A longer `en-03` run with `--n-gen 512` also kept greedy output identical:
  MTP auto decoded in 16.342 s (286 rounds, 202/337 drafts accepted), while
  DFlash auto decoded in 18.929 s (303 DFlash rounds, 188/343 accepted, plus
  12 suffix rounds).  The longer run also kept acceptance and width decisions
  stable past the 16-round policy warmup.
- The converted TensorFold base `base-q8_0.gguf` also ran: decode time was
  7.640 s (code-02), 5.186 s (en-03), and 5.087 s (ko-03), with DFlash
  acceptance 69/95, 46/85, and 35/97.
- Server greedy check: a `/v1/chat/completions` request with `temperature: 0`
  and 24 tokens returned identical `content` and `reasoning_content` with and
  without `--dflash-model`; the DFlash request logged
  `dflash rounds=8 accepted=16/19 (84%) confirmed/round=3.00 ... 26.3 tok/s`
  and `predicted_ms` 914 versus 1348 for no draft.
- `nano_mtp_check mxfp4`, `verify`, `observe`, `fresh`, and `heads` pass after
  the shared kernel changes; the MTP kernels and verification path did not
  change.
- `glimmer_run` loaded the existing Glimmer
  `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` and completed a 6-token run with
  `--draft-k 3` (4 proposal rounds, 0/9 accepted on the two-token smoke
  prompt), so the Glimmer config and selector path still execute.
