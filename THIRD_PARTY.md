# Third-Party Notices & Attributions

Which files in `swik` come from, or follow, which upstream project.

## 1. llama.cpp / ggml

- **Repository**: https://github.com/ggml-org/llama.cpp
- **Commit**: `9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe` (tag `b13721`)
- **License**: MIT, full text below
- **What was referenced / ported in design**:
  - `ggml/src/ggml-common.h` & `ggml/src/ggml-quants.c` → I-Quant codebook tables
    (`iq1s_grid`, `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`,
    `iq3s_grid`, `ksigns_iq2xs`, `kmask_iq2xs`, `kvalues_iq4nl`) in
    `hip/quant_tables.h`, `src/nano/quant_tables.rs` and
    `src/probe/iq2s_tables.rs`, and block dequantization formulas (`Q8_0`,
    `Q2_0`, `Q2_K`, `Q3_K`, `Q4_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`,
    `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) in `hip/quant_matmul.hip` and
    `hip/quant_wmma16.hip`.
  - `src/models/muse-glimmer.cpp` → Glimmer 1.5 (`muse-glimmer`) architecture
    specification (weightless `embd_norm`, SWA Interleaved RoPE / Global NoPE,
    elementwise `attn_gate`, `post_norm_eps = 1e-8`, `logit_scale` + `softcap`)
    → `src/glimmer_gpu.rs`.
  - `src/llama-vocab.cpp` (`inkling2` pre-tokenizer: contractions stay attached to
    the preceding word) → `pretokenize_bpe` in `src/tokenizer.rs`.

The benchmark C++ harnesses under `benchmarks/` use llama.cpp's public API and
headers. They are not part of the swik library.

*(Note: The prebuilt `llama-completion` / `libllama.so` used during local parity
testing was built from `llama.cpp` commit `cbe12fcef`, build 13638, MIT License.)*

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. OpenAI GPT-2 Byte-Level BPE Table

- **Reference**: OpenAI GPT-2 `bytes_to_unicode()` bijection (MIT License)
- **Where used**: `build_gpt2_byte_tables()` in `src/tokenizer.rs`.

## 3. Strata

- **Repository**: https://github.com/Niko1221/Strata
- **License**: MIT, full text below
- **What came from where** (Strata paths are under `engine/src/glimmer/`):
  - `glimmer_suffix.hpp` → `SuffixDrafter` in `src/dflash.rs`.
  - `glimmer_engine.cu` (`draft_propose`) → `DFlashModel::propose` in `src/dflash.rs`.
  - `glimmer_kernels.cuh` (`k_dflash_conv`) → the `dflash_conv_*` kernels in
    `hip/elementwise.hip`.
  - Design of the 4-superblock/wave `Q8_1` dot mapping and of load-time `IQ1`
    repacking (`RP2_IQ1`) → `hip/quant_matmul.hip`.
- Design of tree speculation (a best-first tree of draft tokens verified in one
  pass) → `propose_tree` in `src/dflash.rs` and the tree attention kernel in
  `hip/attention.hip`.
- Idea of decoding IQ codes without a lookup table after repacking them at load
  time (`RP4_*`, off by default) → `hip/quant_matmul.hip` and
  `hip/quant_wmma16.hip`.
- Design of the interleaved 16-row x 256-column verify weight layout
  (lane-contiguous 128-bit weight loads with side metadata) →
  `hip/quant_wmma16.hip` (`il_*` helpers, IL repack/unpack and the IL
  IU8/FP16 WMMA kernels) and load-time upload in `src/glimmer_gpu.rs`. The
  implementation is independent code written for swik; no Strata source was
  copied.
- Design of the fused verify projection dispatch (one launch over up to four
  matrices that share one activation, with each workgroup assigned to an op)
  → `matmul_quant_wmma16_i8_il_fused_kernel` in `hip/quant_wmma16.hip` and the
  QKVG / gate+up dispatch in `src/glimmer_gpu.rs`. Independently implemented;
  no Strata source was copied.
- Design of ordering promotion copies before the next decode round with an event
  (`ev_promo`, `promo_pending` in `engine/src/nemochonk/ncx/ncx_main.cu`) →
  `promoted` in `src/nano_moe/run.rs`. Independently implemented; no Strata
  source was copied.

```text
MIT License

Copyright (c) 2026 Niko1221 and the Strata contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 4. DFlash 2 (method)

- **By**: Inco AI / z-lab, https://inco.ai/blog/dflash2/ and https://github.com/z-lab/dflash
- **Where used**: the draft model and its Markov selector, run by `src/dflash.rs`,
  `hip/attention.hip` and `hip/elementwise.hip`. The draft model weights are not
  part of this repository.

## 5. Muse Glimmer chat template

- **Where used**: `format_glimmer_chat()` in `src/tokenizer.rs` reproduces the turn
  format and default system text of the model's GGUF `tokenizer.chat_template`
  (Meta). The model weights are not part of this repository.

## 6. Benchmark models and data

The model weights and benchmark datasets are not redistributed in this
repository. The benchmark scripts only reference local files.

- **Muse Glimmer 1.5 30B**: [ISTA-DASLab model card](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF).
  Check the model card for the weight license and usage terms.
- **DFlash-2**: [z-lab/dflash](https://github.com/z-lab/dflash). The draft method
  is described in the repository; the draft weights are not included here.
- **NemoChonk / Mistral 5 Nano**: [ISTA-DASLab model card](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF)
  and [Mistral model repository](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview).
  The weights are not included here.
- **Prompts and questions**: `benchmarks/prompts.json`,
  `benchmarks/expert_usage/questions.json`, `benchmarks/expert_usage/tools.json`
  and `benchmarks/nano_cpu/prompts.json` are original to this repository.
- **Local datasets**: the repository does not redistribute the 300-conversation
  dataset or Wikipedia/code-repository text. If you build such a dataset
  locally, follow the source licenses (Wikipedia text is CC BY-SA 4.0; code
  repositories keep their own licenses).

## 7. Rust Crate Dependencies (Cargo.toml)

- `half` (MIT OR Apache-2.0) — IEEE 754 `f16` / `bf16` conversions.
- `memmap2` (MIT OR Apache-2.0) — memory-mapped GGUF file I/O.
- `rayon` (MIT OR Apache-2.0) — deterministic row-parallel matrix-vector product.
- `serde` and `serde_json` (MIT OR Apache-2.0) — JSON metadata and benchmark
  output.

## 8. AMD rocjitsu hardware math models

- **Repository**: https://github.com/ROCm/rocm-systems
- **Paths**: `emulation/rocjitsu/lib/arith/src/math/exp_model.h` and
  `emulation/rocjitsu/lib/arith/src/math/rcp_model.h` (develop branch, fetched
  2026-12-29; see also PR #17899).
- **License**: MIT, full text below
- **What was used**: the empirical RDNA3/4 `v_exp_f32` and `v_rcp_f32` fixed-point
  models, coefficient tables and sparse correction tables. `src/nano/expert/activation.rs`
  uses those tables and a Rust implementation of the same
  arithmetic to reproduce the RDNA4 device `tanhf` lowering bit for bit. The
  GPU kernels still call the device `tanhf`; no rocjitsu code is linked into
  swik.

```text
MIT License

Copyright (c) 2026 Advanced Micro Devices, Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 9. vLLM (FP8 KV cache format)

- **Repository**: https://github.com/vllm-project/vllm (Apache-2.0)
- **What was used**: the number format of its `fp8_ds_mla` cache for Mistral 5
  (`vllm/models/mistral/mistral5/nvidia/sparse_mqa_fp8_cache.py` and `indexer.py`,
  read 2026-12-30): K, V and indexer keys as E4M3 with one power-of-two scale per
  128 values, the smallest that keeps them within 448 → `hip/nano_sparse.hip` and
  `src/nano/fp8.rs`. The byte layout and the code are swik's own.

## License scope

The MIT license in [LICENSE](LICENSE) covers the swik source code and
documentation. It does not cover model weights, third-party datasets, or
third-party trademarks. Those remain under their own terms.
