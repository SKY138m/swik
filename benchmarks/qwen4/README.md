# Qwen4-35B-A3B: second MoE investigation and placement budget

This report covers the Qwen4-35B-A3B (`qwen4exp`) reader and byte-level
placement budget. It is a design step: no Qwen4 inference kernels are added
here. The budget uses the same VRAM/RAM/SSD model as the NemoChonk planner, with
Qwen4 geometry and host weights supplied by the model.

Status: the reader and budget are complete; the budget-side model values are
complete; the warehouse and CPU payload generalization is partial and listed as
next work below.

## Files read

The prepared main trunk is a 40-block file without the MTP draft block:

| file or tensor group | bytes | GiB | tensors |
| --- | ---: | ---: | ---: |
| main trunk file | 15,051,128,128 | 14.02 | 1,021 |
| main experts (40 x 256 x 3 matrices) | 12,108,955,648 | 11.28 | 120 |
| token embedding | 1,017,118,720 | 0.95 | 1 |
| other main weights | 1,914,040,832 | 1.78 | 900 |
| header, metadata, alignment padding | 11,012,928 | 0.01 | - |
| PLE table file | 21,760,487,616 | 20.27 | 1 |
| PLE table tensor (`per_layer_token_embd.weight`, Q8_0, 128 x 160,003,584) | 21,760,487,424 | 20.27 | 1 |
| PLE file header | 192 | 0.00 | - |
| plan total (main + PLE file) | 36,811,615,744 | 34.28 | 1,022 included tensors |

The official split was also read:

| file | bytes | blocks | tensors |
| --- | ---: | ---: | ---: |
| first split | 15,537,914,144 | 41 (40 main + 1 MTP) | 911 |
| second split | 21,760,487,616 | - | 1 (the PLE table) |

The MTP block (`blk.40`) is 486,792,192 bytes in 30 tensors. It is excluded
from the main placement. Subtracting its tensor payload from the first split and
adding the PLE file gives a plan total of 36,811,609,568 bytes. The 6,176-byte
difference from the prepared trunk is file padding, not model data.

Implementation references: `llama.cpp/src/models/qwen4exp.cpp`,
`llama.cpp/conversion/qwen4exp.py`, `llama.cpp/src/llama-memory-hybrid-idx.cpp`,
`llama.cpp/src/llama-hparams.cpp` and the Qwen4 chat template in the GGUF.

The expert tensors use IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S and IQ3_S. Per-expert
layer averages range from 729,088 B to 1,351,680 B; the average over all
10,240 experts is 1,182,515 B.

## Architecture from metadata

| property | value |
| --- | --- |
| architecture | `qwen4exp` |
| main blocks | 40 |
| recurrent layers | 30 (Gated DeltaNet) |
| sparse-attention layers | 10 (QSA, indices 3, 7, 11, ..., 39) |
| expert count / used | 256 / 8 per layer, plus one shared expert |
| expert path | 2048 -> 512 (gate and up), 512 -> 2048 (down) |
| embedding / attention | 2048; 16 heads, 2 KV heads; K and V length 256 |
| QSA indexer | 4 heads x 128, top-k 2048, compression ratio 4 |
| Gated DeltaNet | 16 groups x 128 state, conv 4, inner 4096, dt rank 32 |
| hyper-connections | 4 streams, low rank 256 |
| PLE | layer 1, n-gram 3, 8 heads per n-gram (16 heads total), conv 4, row dim 128 |
| context limit | 1,048,576 tokens |

The QSA layers store both the raw indexer key and one pooled key beside it.
The estimated cache footprint is:

- QSA KV: 10 layers x 2 KV heads x (256 + 256) values x 2 B = 20,480 B per
  token at F16.
- Indexer keys: 10 layers x 1 cached key head x (128 raw + 128 pooled) x 2 B =
  5,120 B per token at F16. The indexer K projection writes one 128-wide key
  row; the four query heads score against it.
- Total: 25,600 B per token at F16, 12,800 B at FP8.

The Gated DeltaNet state and convolution tail are 30 x (524,288 + 24,576) x
4 B = 65,863,680 B (62.81 MiB), using F32 state as in the qwen4exp graph. The
model setup selects F32 for both recurrent state types
(`llama.cpp/src/llama-model.cpp:3143-3144`). The budget reserves 63 MiB for it.
All ten QSA layers have compression ratio 4; llama.cpp requires QSA layers to
share one ratio.

## Component table

| component | decision | notes |
| --- | --- | --- |
| GGUF metadata/tensor reader | tweak | Existing reader handles BF16, F32, Q8_0 and the IQ types used by the experts. Q5_K and Q6_K block sizes were added for the output and attention tensors. |
| Placement budget core | tweak + new adapter | Shared byte calculator and report; Qwen4 supplies geometry, host weights, GDN/MTP reserves and per-token state sizes. |
| Tokenizer and chat template | tweak | The file marks `tokenizer.ggml.pre=qwen4` and carries an 11,670-byte chat template. Tokenizer pre-tokenization and tool/chat formatting still need checking. |
| Expert warehouse | tweak | Layer counts, slot capacities, RAM chunks, direct I/O, score/LRU replacement and D2H/H2D paths are model-independent. The expert payload contract is still exactly two slices (up and down), so Qwen4 needs gate + up + down slot geometry. |
| CPU expert compute | tweak + new kernels | Existing IQ dot kernels cover the expert quantization formats. The path is fixed to `relu_sqr` and two matrices; Qwen4 needs SiLU and three matrices. The shared expert uses Q8_0. |
| GPU MoE expert dispatch | tweak/new | Slot table, replacement and transfer code can be reused. The expert output kernel must accept gate, up and down and the top-8 weighted sum; the shared expert is a separate Q8_0 SiLU FFN. |
| Router | new | `ffn_gate_inp` selects top-8 with softmax and `expert_weights_scale`; the shared expert has its own sigmoid gate (`ffn_gate_inp_shexp`). |
| Gated DeltaNet | new (state/conv plumbing reusable) | 30 layers, sigmoid output gate rather than SiLU, convolution state and recurrent state. |
| QSA sparse attention | tweak/new | Sparse-attention structure and KV chunks are reusable in concept, but head counts, K/V size, pooling and indexer cache differ from the incumbent sparse layers. |
| Hyper-connections | tweak/new | Four streams, low-rank 256, separate mix/combine around attention and FFN. Combine uses `2 * sigmoid(inject)` scatter weights, not a plain add. The incumbent has three streams. |
| PLE | new | N-gram hash, table lookup, convolution and per-layer projections. The 20.27 GiB table lives in the second split and stays in host RAM. |
| Shared expert | tweak/new | 512-wide SiLU FFN with a per-token sigmoid gate. |
| Output head and final mixer | tweak/new | The final hyper-connection mixer is the output norm; the output matrix is Q6_K. |
| MTP block | out of scope | `blk.40` is excluded from the budget and from the main placement. |

## Router timing and ordering

NemoChonk computes `ffn_gate_inp` before the block, so the CPU expert work can
start while the block's attention is still on the GPU.

Qwen4 cannot do that. In `llama.cpp/src/models/qwen4exp.cpp`,
`ffn_gate_inp` is computed inside `build_layer_ffn`, after attention and after
the FFN hyper-connection mix. The router result is only known at that point.
The required order is:

1. PLE update for a PLE layer (layer 1), then attention hyper-connection mix.
2. Gated DeltaNet or QSA attention, including indexer pooling/top-k for QSA.
3. Attention hyper-connection combine, then FFN hyper-connection mix.
4. Router logits and top-8 on the GPU. Apply `expert_weights_scale`.
5. Start routed experts and the shared expert. The shared expert only needs the
   same FFN input and its sigmoid gate, so it can run alongside the routed
   experts.
6. Wait for all selected experts, sum the routed outputs, add the gated shared
   expert, then run the FFN hyper-connection combine.
7. If every expert of the layer is in VRAM, steps 4-5 can continue on the same
   GPU stream without a host wait. If a selected expert is on CPU or SSD, the
   wait happens inside the block, after the router result is available.

There is therefore no pre-block CPU overlap for Qwen4. A shared engine loop
should branch on whether the model exposes router results before the block.

## Model-provided values and partial completion

The budget had four NemoChonk defaults baked into the planner: a 50 MiB
state/rewind reserve, a 520 MiB MTP reserve with 128 resident experts, a 300 MiB
workspace, and a RAM cap that did not subtract host weights. These are now
model fields. The NemoChonk values remain the defaults, so its report is
unchanged. Qwen4 supplies:

- 63 MiB for the Gated DeltaNet state reserve;
- 0 MiB MTP and 0 resident draft experts;
- 300 MiB workspace;
- host-weight-aware RAM cap: `min(half RAM, available - 4 GiB - host weights,
  expert total)`, where host weights are the token embedding plus the PLE
  table.

This item is **partially complete**. The budget-side defaults are now
model-provided, but the expert payload and CPU compute generalization is not
done. Qwen4 has no expert consumer yet, so changing the warehouse and CPU hot
paths now would touch NemoChonk without a Qwen4 path to test against.

No Mistral names or dimensions remain in the production warehouse code. The
remaining Nano-shaped points are:

- `src/warehouse.rs:103`: `ExpertSpec` has exactly `up` and `down`;
  `src/warehouse.rs:152`: `LayerGeometry` stores one `down_offset`; the
  fingerprint, validation and slot sizing also assume two slices
  (`src/warehouse.rs:53-56`, `869-871`, `891-909`).
- `src/warehouse.rs:2119-2131`: D2H copy reads the up and down slices at fixed
  offsets; `src/warehouse.rs:2226-2255`: the file/RAM load path does the same.
- `src/nano/expert/forward.rs:32`: the CPU expert signature takes one up and
  one down matrix; `src/nano/expert/forward.rs:122`: the activation is fixed to
  `relu_sqr`.

These are the next implementation items before Qwen4 experts can execute, and
the new kernels are listed below.

## New kernel list

These are the kernels the next implementation step needs. Existing IQ dot
kernels, generic Q8_0/BF16 GEMMs, RoPE/RMS norm and the SSD/RAM/VRAM transfer
and replacement paths can be reused where noted.

1. **Router top-k softmax**: `ffn_gate_inp` with `expert_weights_scale`, top-8,
   plus the per-token sigmoid gate for the shared expert.
2. **Three-matrix expert kernel**: gate and up projections, SiLU, down
   projection, and weighted sum of the selected experts. CPU scalar/AVX2/AVX-512
   and GPU paths are needed; the existing IQ dot kernels can be reused for the
   matrix rows. The shared expert uses the same SiLU path with Q8_0 weights.
3. **QSA pooling and indexer scoring**: pool keys every compression ratio 4
   tokens, score 4 x 128 indexer heads with the 1/sqrt(128) scale, and select
   top-k 2048. The cached row holds raw and pooled keys.
4. **QSA sparse attention**: 16 heads, 2 KV heads, K/V length 256, attending to
   the selected rows and the incomplete tail.
5. **Gated DeltaNet recurrence**: causal convolution, gated delta state update
   and sigmoid output gate for 30 layers.
6. **Hyper-connection mix/combine**: four residual streams with low-rank 256
   projections around attention and FFN.
7. **PLE lookup and layer path**: host-side n-gram hash to table row indices,
   table gather from Q8_0, convolution and the layer-1 projections/gates.
8. **Output side**: Q6_K output projection and hyper-connection head mixer;
   these may reuse generic norm/GEMM kernels but need the 4-stream layout.

## Placement command and results

The binary reads the main file and the optional PLE table file:

```text
swik budget -m <trunk40.gguf> --ple <ple-table.gguf> \
  --vram-gib 16 --ram-gib 32 --ctx 32768
swik budget -m <trunk40.gguf> --ple <ple-table.gguf> \
  --vram-gib 16 --ram-gib 32 --ctx 262144
swik budget -m <first-split.gguf> --ple <ple-table.gguf> \
  --vram-gib 16 --ram-gib 32 --ctx 32768
swik budget -m <trunk40.gguf> --ple <ple-table.gguf> --json
```

`--ple` is optional for a prepared trunk that omits the table, but the report
warns that host RAM is then understated. When the first split is passed, the
budget recognizes `qwen4exp.nextn_predict_layers=1` and excludes `blk.40`.

The VRAM reserve is 900 MiB, workspace is 300 MiB, the Gated DeltaNet reserve
is 63 MiB and MTP is 0. Unless noted, K/V is F16. Slot counts are approximate
and use the average expert size of 1,182,515 B.

| VRAM | RAM | context | VRAM experts | RAM experts | SSD experts | RAM safe cap | note |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 16 GiB | 32 GiB | 32K | 10,240 (11.28 GiB) | 0 | 0 | 6.79 GiB | all experts fit VRAM; 937 MiB unused |
| 16 GiB | 32 GiB | 262K | 6,105 (6.72 GiB) | 4,135 (4.55 GiB) | 0 | 6.79 GiB | all experts fit VRAM + RAM |
| 16 GiB | 28 GiB | 262K | 6,105 (6.72 GiB) | 2,530 (2.79 GiB) | 1,605 (1.77 GiB) | 2.79 GiB | all three tiers used |
| 16 GiB | 16 GiB | 262K | 6,105 (6.72 GiB) | 0 | 4,135 (4.55 GiB) | 0.00 GiB | host weights alone are 21.21 GiB; RAM is insufficient |
| 24 GiB | 64 GiB | 262K | 10,240 (11.28 GiB) | 0 | 0 | 11.28 GiB | all experts fit VRAM |
| 32 GiB | 64 GiB | 1M | 3,608 (3.97 GiB) | 6,632 (7.30 GiB) | 0 | 11.28 GiB | KV is 25.0 GiB at F16 |

Host weights are 21.21 GiB: 0.95 GiB token embedding plus 20.27 GiB PLE table.
At 32 GiB RAM this leaves a 6.79 GiB expert cap after the 4 GiB guard. The
32K case also shows the effect of the PLE table: without `--ple`, the report
counts only the 0.95 GiB token embedding and would overstate available RAM.

For every case above, the file-sum, expert-coverage, placement-sum and VRAM-row
checks pass. The 16 GiB RAM case reports a RAM warning rather than pretending
the plan is feasible.

## Validation

- New unit tests cover the reference Qwen4 dimensions, KV/GDN state numbers,
  the 16 GiB/32K placement, the 262K placement, the 16 GiB RAM limit and FP8 KV.
- The full test run passes 114 tests with 2 ignored; the CPU-only library run
  passes 79 tests.
- The real trunk and PLE files produce a file-sum check of OK, 10,240 covered
  experts and a placement total of 10,240.
- The first split gives the same 10,240 experts and excludes the 30 MTP
  tensors (486,792,192 bytes); its plan total is consistent with the prepared
  trunk apart from 6,176 bytes of repacking padding.
- The NemoChonk text budget output is byte-identical before and after the
  changes (same 16 GiB/32 GiB/32K command).

### NemoChonk inference smoke

A baseline binary built from the previous commit and the current build were
run alternately, four times each, with a fixed prompt (`--raw`), greedy
decoding, 32 tokens, 4,096 context, 5,000 expert slots, draft off:

- All eight runs produced the same 32 answer tokens (identical token hash) and
  the same generated text.
- Baseline decode time was 52.52-53.52 ms per token (mean 53.00 ms; 18.68-19.04
  tok/s). Current decode time was 52.42-56.19 ms (mean 53.42 ms; 17.80-19.08
  tok/s). One current run was a 56.19 ms outlier; its other three runs were
  52.42-52.60 ms. The difference is within the observed run-to-run scatter.
- The smoke used the GPU-only path with no draft model. It is a regression
  check, not a new performance result.

## Limits and next work

- No Qwen4 block, router, expert or attention kernel is executed yet. The
  component table and kernel list are the implementation plan.
- The warehouse's two-matrix expert payload and the CPU expert path's fixed
  ReLU-square activation must be generalized to gate/up/down and SiLU before
  Qwen4 experts can be loaded or computed.
- The QSA and Gated DeltaNet cache sizes are derived from the qwen4exp graph
  and metadata, not from a live Qwen4 cache. Verify the indexer element type and
  alignment when the cache is implemented.
- The PLE table must be accounted for in every launch: the full model cannot use
  16 GiB RAM with the 20.27 GiB table in host memory.
- The RAM plan conservatively charges the whole PLE table. A per-token lookup
  needs only a few rows, so an mmap-backed table would reduce resident host
  memory; that is an implementation choice, not what this budget assumes.
- PLE convolution history is a separate cache row, not part of the Gated
  DeltaNet reserve or the per-token KV count. For layer 1 it is
  `(4 - 1) * 3 * 4 * 2048 = 73,728` elements, about 0.28 MiB at F32; it should
  be added when the cache is implemented.
- MTP is excluded. The router timing section explains why the pre-block CPU
  overlap used for NemoChonk does not carry over to Qwen4. When MTP is enabled
  later, it reads `h_nextn` from the last hyper-connection residual.
