# Third-Party Notices & Attributions

Which files in `swik` come from, or follow, which upstream project.

## 1. llama.cpp / ggml

- **Repository**: https://github.com/ggml-org/llama.cpp
- **Commit**: `9835ebd03ce75497e8c6ab04397d1ef4a5c47ebe` (tag `b13721`)
- **License**: MIT, full text below
- **What was referenced / ported in design**:
  - `src/models/lfm3.cpp` & `src/models/lfm-base.cpp` → LFM3 hybrid layer graph,
    ShortConv1D (`B`/`C`/`X` split, `l_cache = 7` causal depthwise conv), per-head
    sigmoid attention gate, sandwich post-norms, and full/SWA attention layout
    implemented in `src/model.rs` and `src/ops.rs`.
  - `src/llama-hparams.h` (`is_masked_swa`, `LLAMA_SWA_TYPE_STANDARD`) → sliding
    window boundary condition (`pos - k_pos < n_swa`) in `src/ops.rs`.
  - `src/llama-model.cpp` & `ggml/src/ggml-cpu/ops.cpp` (`ggml_rope_cache_init`,
    `ggml_compute_forward_rope_flt`, `GGML_ROPE_TYPE_NEOX`) → NeoX rotary embedding
    and `rope_freqs.weight` frequency divisor formula in `src/ops.rs`.
  - `src/llama-vocab.cpp` (`tokenizer_pre == "lfm2"`, `LLAMA_VOCAB_PRE_TYPE_LLAMA3`)
    → pre-tokenizer rules and `ignore_merges` behavior in `src/tokenizer.rs`.
  - `ggml/src/ggml-common.h` & `ggml/src/ggml-quants.c` → I-Quant codebook tables
    (`iq1s_grid`, `iq2xxs_grid`, `iq2xs_grid`, `iq2s_grid`, `iq3xxs_grid`,
    `iq3s_grid`, `ksigns_iq2xs`, `kmask_iq2xs`, `kvalues_iq4nl`) in
    `hip/quant_tables.h` and block dequantization formulas (`Q8_0`, `Q2_0`,
    `Q2_K`, `Q3_K`, `Q4_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`,
    `IQ3_XXS`, `IQ3_S`, `IQ4_XS`) in `hip/quant_matmul.hip` and
    `hip/quant_wmma16.hip`.
  - `src/models/muse-glimmer.cpp` → Glimmer 1.5 (`muse-glimmer`) architecture
    specification (weightless `embd_norm`, SWA Interleaved RoPE / Global NoPE,
    elementwise `attn_gate`, `post_norm_eps = 1e-8`, `logit_scale` + `softcap`)
    → `src/glimmer_gpu.rs`.
  - `src/llama-vocab.cpp` (`inkling2` pre-tokenizer: contractions stay attached to
    the preceding word) → `pretokenize_bpe` in `src/tokenizer.rs`.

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

## 6. Rust Crate Dependencies (Cargo.toml)

- `half` (MIT OR Apache-2.0) — IEEE 754 `f16` / `bf16` conversions.
- `memmap2` (MIT OR Apache-2.0) — memory-mapped GGUF file I/O.
- `rayon` (MIT OR Apache-2.0) — deterministic row-parallel matrix-vector product.
