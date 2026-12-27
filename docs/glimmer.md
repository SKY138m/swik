# Glimmer 1.5 (30B) 이식 설계서 (`docs/glimmer.md`)

`swik`의 최종 목표 모델인 **Muse Glimmer 1.5 30B**(`Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_XXS.gguf`, 11.76 GiB)를 RX 9070(`gfx1201`)에서 정확하게 구동하기 위한 사전 분석 문서입니다.
이번 1단계 목표는 **속도가 아니라 정확도(비전·드래프트 제외, `llama.cpp`와 256토큰 greedy 완전 일치)**입니다.

---

## 1. 대상 GGUF 파일 및 양자화 구성

- **파일**: `Muse-Glimmer-1.5-30B-GSQ-RCO-CHiPS-Abliterated-IQ3_XXS.gguf` (GGUF v3, **11.76 GiB**, 총 **731개 텐서**)
- **특징**: 단일 양자화가 아니라 **GSQ-RCO 혼합 양자화**로, 총 **15가지 GGML 데이터 타입**이 섞여 있습니다.

| 분류 | GGML 타입 | 텐서 수 | 원소 수 (십억) | 사용 위치 |
|---|---|---:|---:|---|
| 비양자화 | `F32` (0) | 313 | 0.001B | 모든 RMSNorm (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, `attn_q_norm`, `attn_k_norm`, `output_norm`) |
| 비양자화 | `BF16` (30) | 1 | 1.345B | `token_embd.weight` (`[6656, 202048]`, 2.50 GiB) |
| Legacy | `Q8_0` (8) | 104 | 0.177B | 전 층(52층) `attn_k.weight`, `attn_v.weight` |
| K-Quant | `Q2_K` (10) | 23 | 2.106B | `ffn_gate/up/down`, `attn_q/gate/output` 일부 |
| K-Quant | `Q3_K` (11) | 30 | 2.086B | `attn_output`, `ffn_down`, `attn_q` 등 일부 |
| K-Quant | `Q4_K` (12) | 4 | 0.109B | `attn_q/gate/output` 일부 |
| I-Quant | `IQ1_S` (19) | 11 | 0.722B | `attn_gate/q`, `ffn_gate/down` 일부 |
| I-Quant | `IQ1_M` (29) | 13 | 0.671B | `attn_gate/q`, `ffn_gate` 일부 |
| I-Quant | `IQ2_XXS` (16) | 19 | 0.941B | `attn_q/gate/output`, `ffn_gate` 일부 |
| I-Quant | `IQ2_XS` (17) | 22 | 1.339B | `attn_gate/q`, `ffn_gate/down/up` 일부 |
| I-Quant | `IQ2_S` (22) | 48 | 4.901B | `ffn_gate/up/down`, `attn_gate/q/output` 다수 |
| I-Quant | `IQ3_XXS` (18) | 61 | 5.572B | 전 투영층 주요 가중치 |
| I-Quant | `IQ3_S` (21) | 65 | 5.575B | 전 투영층 주요 가중치 |
| I-Quant | `IQ4_XS` (23) | 9 | 1.669B | **`output.weight` (`lm_head`)** + 일부 어텐션/FFN |
| **표준 2-bit** | **`Q2_0` (42)** | 8 | 0.641B | `ffn_up`(3), `attn_q`(2), `attn_gate`(1), `attn_output`(1), `ffn_down`(1) |

> **`GGML_TYPE = 42` (`Q2_0`)**:
> `llama.cpp`에 정식으로 포함된 2-bit 양자화 타입입니다.
> 블록 구조는 **64원소당 18바이트**(`fp16 d` 2바이트 + 2비트 코드 16바이트, `val = (q - 1) * d`, `q ∈ {0, 1, 2, 3}`)입니다.

---

## 2. Glimmer 1.5 30B 구조

| 항목 | Glimmer 1.5 30B (`muse-glimmer`) | 주의할 차이점 |
|---|---|---|
| **총 층 수 / 구성** | **52층 순수 어텐션** (SWA 39 + Full 13, `3:1` 패턴 반복) | **ShortConv 없음**, 모든 층이 Attention + Dense SwiGLU |
| **차원** | **`n_embd=6656`**, **`n_ff=19968`** (`3 × n_embd`) | `q_dim = 4096 != n_embd = 6656` |
| **어텐션 헤드 (GQA)** | **`n_head=32`**, **`n_kv=2`** (**`16:1`**), `head_dim=128` | GQA 비율이 4배 커짐 (KV 캐시는 층당 매우 작음) |
| **슬라이딩 윈도우** | **`swa_window = 2048`** (`sliding_window_pattern` 배열로 지정) | 39개 SWA 층, 13개 Global 층 |
| **위치 인코딩 (RoPE)** | SWA 39층: **Interleaved(NORM) RoPE** (`(2i, 2i+1)`, `base=500,000`, 전 차원 128) / **Global 13층: NoPE (RoPE 미적용!)** | **RoPE 페어링 방식과 Global NoPE가 완전히 다름** |
| **RMSNorm epsilon** | Pre-norm & QK-norm: **`1e-5`**, **Post-norm (`post_attention_norm`, `post_ffw_norm`): `1e-8`** | **Post-norm epsilon 차이(`1e-8`) 필수 반영** |
| **어텐션 게이트 (`attn_gate`)** | **원소별 게이트** (`[4096, 6656]` = `[q_dim, n_embd]`) | `attn_out[i] *= sigmoid(attn_gate[i])` (4096 원소 전체) |
| **임베딩 / LM Head** | **Untied**: `token_embd`=`BF16` (**호스트 RAM 상주**, 필요한 행만 GPU 전송으로 VRAM 2.5 GiB 절약) + **직후 가중치 없는 `embd_norm` (`RMSNorm`, `eps=1e-5`)**, `output.weight`=`IQ4_XS` (vocab **`202,048`**) | **`embd_norm` 필수**, RAM 상주 임베딩으로 VRAM 여유 크게 확보 |
| **최종 로짓 후처리** | **`logit_scale = 0.1961161345` (`1/√26`) + `softcap = 20.0`** | `logits = 20.0 * tanh((logits * 0.1961161345) / 20.0)` |
| **토크나이저** | `gpt2` BPE (`vocab=202,048`, `bos=200000`, `eos=200001`, `add_bos=true`) | 기존 BPE 토크나이저 재사용 가능 (특수토큰/BOS 확인) |
| **VRAM 예산 (9070 15.9 GiB)** | GPU 상주 가중치 **`9.26 GiB`** (`token_embd` 2.50 GiB는 호스트 RAM 유지 → 여유 ~6.6 GiB) | F16 KV 캐시(4K 컨텍스트 ≈ 208 MiB) + 활성화 버퍼를 매우 넉넉하게 수용 가능 |

---

## 3. 새로 필요한 구성 요소 및 커널 목록

### A. GGUF 파서 / 모델 로더 (Rust)
1. **GGML 타입 확장 (`src/gguf.rs`)**: `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `BF16`, `Q2_0`(42) 총 14개 신규 타입 메타데이터(블록 크기/바이트 크기) 및 raw byte 업로드 지원.
2. **`muse-glimmer` 설정/모델 구조체**: `sliding_window_pattern`, `logit_scale`, `final_logit_softcapping`, `post_norm_eps = 1e-8`, untied `output.weight`, `q_dim != n_embd` 지원.
3. **1단계 CPU/GPU 역양자화 정답지**: 모든 13개 양자화 포맷(K-quant 3종 + I-quant 8종 + `Q8_0` + `Q2_0`)의 정확한 디코드 테이블(`iq2xxs_grid`, `iq3s_grid` 등 — `llama.cpp` 구현 참고 시 `THIRD_PARTY.md`에 명시).

### B. 신규 HIP C++ GPU 커널
1. **양자화 행렬곱 커널 (`hip/quant_matmul.hip`)** — 1단계 핵심:
   - 정확도 우선 전략: 13개 양자화 타입(`Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `Q2_0`)을 **블록 단위 F32 역양자화 + F32 누적 dot**으로 처리하는 범용/타입별 GEMV·GEMM 커널 구현 (추후 2단계 속도 최적화에서 `Q8_1` 활성화 양자화 + `dp4a`/WMMA로 확장).
   - 혼합 양자화 때문에 `Q/K/V/gate` 가중치 패킹은 동일 타입일 때만 가능하므로 1단계에서는 텐서별 독립 호출로 단순·정확하게 구현.
2. **호스트 RAM `BF16` 임베딩 조회 + 가중치 없는 `embd_norm` (`eps=1e-5`)**: `token_embd.weight` (`BF16`, 2.50 GiB)는 mmap된 호스트 RAM에 유지하고, 토큰 행(`m × 6656`)만 CPU에서 `F32`로 변환해 GPU로 H2D 전송한 뒤, 직후 `weight = None`인 `RMSNorm(eps=1e-5)`을 적용.
3. **Interleaved (NORM) RoPE + NoPE 지원 (`rope_norm_f32`)**:
   - SWA 39층: `(2*i, 2*i+1)` 페어링, `freq_base = 500,000.0`, `n_rot = 128`.
   - Global 13층: RoPE 건너뛰기(NoPE).
4. **원소별 시그모이드 어텐션 게이트 (`sigmoid_elem_gate_f32`)**:
   - `attn_out[i] *= 1.0f / (1.0f + expf(-attn_gate[i]))` (`i ∈ [0, m * 4096)`).
5. **F16 KV 캐시 쓰기 및 어텐션 (`kv_cache_write_f16`, `attention_f16kv`)**:
   - 52층 F16 KV 캐시(`52 KiB/tok`)로 VRAM 절약 + `GQA 16:1` (`n_head=32, n_kv=2`) 및 `swa_window=2048` 지원. (1단계에서 `llama.cpp` F16 KV 기준과 바로 비교 가능.)
6. **로짓 스케일 + Softcap 커널 (`logit_scale_softcap_f32`)**:
   - `logits[i] = softcap * tanhf((logits[i] * logit_scale) / softcap)` (argmax 전에 적용; 단조 증가라 argmax 자체는 동일하지만 로짓 비교·검증 정확도를 위해 반드시 구현).
7. **Post-norm epsilon 분리**:
   - 기존 `rms_norm_f32` / `post_norm_add_rms_norm_f32`에서 `post_eps = 1e-8`과 `next_eps = 1e-5`를 분리 인자로 전달.
