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
