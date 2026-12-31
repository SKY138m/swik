# HIP emulator

Runs the kernels in `hip/` on a CPU, so two revisions of the Nano engine can be
compared bit for bit without a Radeon card. It says nothing about speed on a
GPU: use `nano_kernel_check` and `nano_run` on a card for that.

```bash
tools/hip_emu/compare.sh OLD_REV NEW_REV [WORK_DIR]   # NEW_REV "." = working tree
```

Needs `clang++`, `cargo`, `python3` and an AVX2 + F16C CPU. No ROCm. Takes about
five minutes; the work directory keeps the build and `*.txt` logs.

It writes a random 7-layer model (GDP, sparse, MoE, dense and no-FFN layers,
32 experts, real widths), builds both revisions with `hipcc` from this folder,
and runs decode, verify + commit, a 34-token prompt, decode with captured expert
graphs, decode with 60% of the missed experts on the CPU, and decode + verify
with few expert slots, so that most picks come from RAM or the SSD (`ram`) or
every pick from VRAM or pinned RAM (`reach`: the GPU fetches them itself),
through `NanoFullModel`. It also runs one sparse layer past 2,048 cached tokens,
and checks that every verify row has the bits of the same token decoded alone.
Every logit and hidden value must be equal. The KV cache is FP16, which every
revision has; `HIP_EMU_KV=fp8` compares two revisions with the FP8 cache. Then
`nano_kernel_check` of the new revision compares single kernels with the ones
they replaced. If the old revision has no `quant_gemv.hip`, it gets the new one,
because that kernel rounds differently (see the note in `compare.sh`).

The router adds its products in another order since "Split the router over 128
waves". Across that commit nothing is bit-equal and the script prints the
largest difference instead; compare the revisions before it and after it
separately. A difference in a router weight of 1e-7 can move a value across a
rounding step of Q8_1, so a few tokens differ by up to about 0.5%.

## How it works

- `hip/hip_runtime.h`: every GPU thread is a fiber. Waves of 32 meet at each
  shuffle and workgroups at each barrier; workgroups run one after another,
  the last one first.
  `__shared__` is a static variable. WMMA, DPP8, permlane and dot products are
  plain C++.
- `hipcc`: turns `build.rs` calls into `clang++` calls with floating-point
  contraction on, like the real `hipcc`.
- `runtime.cc`: replaces `runtime.hip` (host memory, no real streams) and the
  slow parts of `matmul.hip`. `EMU_MATMUL=1` emulates `matmul.hip` as well.
- Kernels launched beside each other (`src/gpu/beside.rs`) are held back and run
  in reverse order, so a kernel that needs another one of its set reads old data.
- `drive.rs`: the comparison run. It also prints the launches, copies, events
  and waits of each token.
- `SWIK_EMU_UNMAPPED=1`: no host memory is mapped for the GPU.

It cannot see races inside a launch, streams that lack an event, missing
memory fences, or code under `SB32_GFX12_ASM` (inline assembly).

To compile one kernel: `tools/hip_emu/hipcc -c hip/x.hip -o /tmp/x.o`.
