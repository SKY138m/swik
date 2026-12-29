# Expert usage recording for Mistral 5 Nano

`expert_record` is a small llama.cpp-based tool that records which experts the
router selects in every MoE block for every prompt and generated token. It is
an optional research tool for the NemoChonk / Mistral 5 Nano model; the model
weights and the recorded conversations are not part of this repository.

The build script targets a Linux llama.cpp shared-library build. See
[docs/windows.md](../../docs/windows.md) for the Windows status.

## Build

```sh
LLAMA_CPP_DIR=/path/to/llama.cpp \
  benchmarks/expert_usage/build.sh
```

The build needs the shared libraries from the existing llama.cpp checkout
(`build/bin/libllama.so*`, `libggml*.so*`) and a CUDA or HIP backend library.
It uses the `cb_eval` callback to read the `ffn_moe_topk-<layer>` tensors, the
same mechanism llama.cpp's `examples/eval-callback` uses.

## Run one prompt

```sh
benchmarks/expert_usage/expert_record \
  -m /path/to/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf \
  -ngl 99 -ncmoe 29 -c 6144 -n 4096 -t 8 \
  --temp 1.0 --top-p 1.0 --min-p 0.005 --top-k 0 --seed 1 \
  -p "대한민국의 수도는 어디인가요? 도시 이름만 한 단어로 답하세요." \
  --out-meta runs/iq2s/ko-01-s1.meta.json \
  --out-bin records/ko-01.bin
```

`--tools-file tools.json` renders the embedded Mistral tool-call template with
the available tools. The model answers with the template's tool-call marker;
the answer is stored in metadata, not printed here.

The script monitors `/sys/class/drm/card*/device/mem_info_vram_*` on Linux and
aborts a run if free VRAM drops below the configured threshold. On other
platforms the monitor is skipped.

## Record format

All integers are little endian.

| Field | Type | Meaning |
| --- | --- | --- |
| `magic` | `char[8]` | `SWIKEXP1` |
| `version` | `uint32` | 1 |
| `n_layers` | `uint32` | 28 |
| `n_experts` | `uint32` | 512 |
| `n_used` | `uint32` | 10 |
| `n_prompt_tokens` | `uint32` | tokens read as the prompt |
| `n_generated_tokens` | `uint32` | tokens written as the answer |
| `n_total_tokens` | `uint32` | `n_prompt_tokens + n_generated_tokens` |
| `layer_ids` | `int32[n_layers]` | real block indices, ascending |
| `experts` | `uint16[n_total][n_layers][10]` | expert ids, token-major |

Each token row has exactly 28 layers and 10 distinct expert ids in `0..511`.
The first `n_prompt_tokens` rows are the prompt-reading part; the remaining
`n_generated_tokens` rows are the answer-writing part. The metadata JSON has
`prompt_token_range`, `answer_token_range`, `thinking_token_range` and
`final_token_range` with the same token positions. Thinking and final-answer
token counts exclude the two boundary markers (`thinking_tokens` and
`final_tokens`); the raw text is in `answer`, and the two clean parts are
`thinking` and `final_answer`. `thinking_found` and `thinking_closed` say
whether both markers were generated before `max_tokens`.

`record_io.py` reads a record and counts expert occurrences:

```sh
python3 benchmarks/expert_usage/record_io.py records/ko-01.bin \
  --meta records/ko-01.meta.json
```

## 20-question suite and quality check

`questions.json` contains 20 prompts mixing Korean, English, code writing, code
fixing, JSON-only answers, two tool calls and two long-document summaries.
`tools.json` defines the two tools. Every question has a deterministic check
used by `grade_report.py`.

```sh
# 20 recorded conversations (IQ2_S, seed 1)
python3 benchmarks/expert_usage/run_suite.py record

# 3 samples per question, both files (IQ2_S seed 1 is reused from records)
python3 benchmarks/expert_usage/run_suite.py quality --models iq2s --seeds 2,3
python3 benchmarks/expert_usage/run_suite.py quality --models iq3s --seeds 1,2,3

# repeat one conversation with the same seed to check the record is identical
python3 benchmarks/expert_usage/run_suite.py repeat --repeat-qid ko-05

# grade and write quality_report.{json,md}
python3 benchmarks/expert_usage/grade_report.py
```

`run_suite.py` launches every model run with `expert_record` and stores logs
only on failure. Model paths default to `models/` under the repository root and
can be overridden with `SWIK_NANO_IQ2S` and `SWIK_NANO_IQ3S`. Results are
written to `records/`, `runs/`, `quality_report.json`, `quality_report.md` and
`repeat_check.json`; these are local run artifacts and are ignored by git.

`grade_report.py` runs model-generated code for some code questions. Treat the
grader as executing untrusted output and run it in a sandbox.

## Requirements

- Linux with a llama.cpp shared-library build (CUDA or HIP backend)
- Python 3
- A local NemoChonk / Mistral 5 Nano GGUF file

The raw conversation datasets, recorded `.bin` files and model weights are not
included in this repository. See [THIRD_PARTY.md](../../THIRD_PARTY.md) for
model and third-party notices.
