# Verification benchmarks and quality checks

These tools replace single-prompt, exact-token-only measurements for the Glimmer
verify path. All prompts use the reference
`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS` model and the reference DFlash-2 draft
unless noted. Model weights are not included in this repository.

The Python scripts need Python 3 and `numpy`. The binaries need a Linux ROCm
build of swik. On Windows, run the scripts with `python` instead of `python3`;
they look for `target/release/<binary>.exe`.

## Prompt suite

`prompts.json` contains 12 raw prompts for each of Korean (`ko`), English (`en`)
and code (`code`). Each raw prompt is wrapped by
`Tokenizer::format_glimmer_chat` with the default `xhigh` reasoning strength, then
tokenized with the model tokenizer. `tokens/<id>.txt` holds the resulting exact
token IDs.

To regenerate the token files from another checkout/model:

```sh
python3 - <<'PY'
import json, subprocess
m = "/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf"
for p in json.load(open("benchmarks/prompts.json"))["prompts"]:
    out = subprocess.check_output(
        ["./target/release/swik", "--tokenize-only", "-m", m, "-p", p["prompt"]],
        text=True,
    )
    open(f"benchmarks/tokens/{p['id']}.txt", "w").write(out.strip() + "\n")
PY
```

## Speed and tokens/round

`bench_suite.py` runs each prompt with speculative decoding for exactly
`--max-tokens` generated tokens. Early EOS stopping is off by default so every
prompt contributes the same number of generated tokens; pass `--stop-eos` to
test the old behavior. It averages decode tok/s and `mtp` (tokens committed per
speculative round) over prompts, with per-language and overall mean ± sample SD.

Point the scripts at your model files with `SWIK_MODEL` and `SWIK_DRAFT`
(`bench_suite.py` also takes `--model` and `--draft`, `quality_eval.py` takes
`--model`). There are no default paths.

```sh
export SWIK_MODEL=/path/to/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf
export SWIK_DRAFT=/path/to/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
python3 benchmarks/bench_suite.py --modes iu8,qkvg,fp16,q8_1 \
  --out /tmp/bench.json
```

Modes are selected with environment switches inside the script: `iu8` forces
`SWIK_VERIFY_QKVG=0` (the unfused baseline), `qkvg` sets
`SWIK_VERIFY_QKVG=1`, `fp16` sets `SWIK_VERIFY_FP16=1`, and `q8_1` sets
`SWIK_VERIFY_Q8_1=1`. QKVG fusion is the default for the 68-workgroup guard used
by this model; setting `SWIK_VERIFY_QKVG=0` remains available for A/B runs.

## F32-reference quality check

`quality_eval.py` (with the `verify_eval` binary) measures distribution quality
rather than exact token identity:

1. `verify_eval ref` loads the model in the raw (non-Tile16, non-IL) layout,
   prefills the prompt in F32, generates 16 greedy continuation tokens in F32,
   saves the prompt-only KV cache, restores it, and records F32 m=16 verify
   logits for the continuation.
2. `verify_eval eval --mode <mode>` loads that same F32 prompt KV cache, verifies
   the same 16 tokens with the selected verify path, and records its logits.
3. The script computes `KL(F32 || mode)` and top-1 agreement per position after
   applying the model's `logit_scale` and `softcap`. Holding the prompt KV cache
   fixed isolates the verify path from prefill differences.

```sh
python3 benchmarks/quality_eval.py --modes iu8,qkvg,fp16,q8_1 \
  --out /tmp/quality.json
```

`--limit-per-lang N` and `--prompt-ids ...` select a subset. F32 prefill is
relatively expensive, so a quality run over all 36 prompts takes several minutes.
The F32 matmul path uses `matmul_quant_f32`; the m=1 GEMV switch supports the
repacked `RP2_IQ1` type used by IQ1_S/IQ1_M weights.

## IL verify tuning

The fused IL verify kernel chooses 4 waves/128 threads when an 8-wave launch
would produce fewer than 112 workgroups (the small QKVG dispatch), and 8
waves/256 threads otherwise (FFN gate/up). Single-matrix IL dispatches that are
both large-N and long-K (`40 <= n_wg_x < 112` and `n_sb256 >= 64`, i.e. FFN
down for this model) use a 416-workgroup split-K target. This keeps the
attention-output path on the default split-K target. With `--profile`,
`SWIK_VERIFY_PROF_FUSED=1` profiles the fused QKVG and FFN gate/up kernels
instead of the split single-kernel path.

## Other benchmark tools

- [`expert_usage/`](expert_usage/README.md): llama.cpp-based expert-routing
  recorder and a 20-question quality suite for NemoChonk / Mistral 5 Nano.
  Requires a Linux llama.cpp shared-library build (CUDA or HIP backend) and a
  local model file.
- [`nano_cpu/`](nano_cpu/README.md): llama.cpp CPU reference harness and logits
  comparison tools for NemoChonk / Mistral 5 Nano. Requires a Linux llama.cpp
  shared-library build, Python 3 and `numpy`.

Both tools write local run artifacts under ignored directories. The raw
datasets, recorded `.bin` files and model weights are not part of this
repository. See [THIRD_PARTY.md](../THIRD_PARTY.md) for third-party notices.
