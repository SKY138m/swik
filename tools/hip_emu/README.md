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
graphs, and decode with 60% of the missed experts on the CPU through
`NanoFullModel`. Every logit and hidden value must be equal. Then
`nano_kernel_check` of the new revision compares single kernels with the ones
they replaced. If the old revision has no `quant_gemv.hip`, it gets the new one,
because that kernel alone rounds differently (see the note in `compare.sh`).

## How it works

- `hip/hip_runtime.h`: every GPU thread is a fiber. Waves of 32 meet at each
  shuffle and workgroups at each barrier; workgroups run one after another.
  `__shared__` is a static variable. WMMA, DPP8, permlane and dot products are
  plain C++.
- `hipcc`: turns `build.rs` calls into `clang++` calls with floating-point
  contraction on, like the real `hipcc`.
- `runtime.cc`: replaces `runtime.hip` (host memory, no real streams) and the
  slow parts of `matmul.hip`. `EMU_MATMUL=1` emulates `matmul.hip` as well.
- `drive.rs`: the comparison run.

It cannot see races between workgroups, streams that lack an event, missing
memory fences, or code under `SB32_GFX12_ASM` (inline assembly).

To compile one kernel: `tools/hip_emu/hipcc -c hip/x.hip -o /tmp/x.o`.
