# `swik` Glimmer 1.5 30B GPU 최적화 기록 (RX 9070 `gfx1201`, GSQ-RCO IQ3_XXS 11.76 GiB)

- **일치 기준**: 최적화 전 `swik` Glimmer 기준 출력(`ko`, `en`, `code` 256토큰)과 100% 일치.

| 단계 | 변경 내용 | Prefill (`tok/s`) | Decode `tg256` (`tok/s`, 3종 평균) | 기준 출력 일치 | 메모 |
|---|---|---:|---:|:---:|---|
| Glimmer 기준선 | 13종 공용 `switch` 양자화 행렬곱 + 호스트 RAM `BF16` 임베딩 + F32 KV | `26.1` (`pp6`) | `21.30` (`21.43 / 21.06 / 21.40`) | 기준선 | 런타임 `switch` + 비연속 블록 로드 + ~1,092 런치/토큰 |
| Opt G1 (13종 템플릿 32-lane 협력 2-row GEMV) | `M=1`에서 13종 타입별 템플릿 커널 + 32-lane이 슈퍼블록 1개를 협력 처리(`float4×2` 연속 로드, 2행/wave) | `26.1` (`pp6`) | **`25.30`** (`25.33 / 25.32 / 25.24`) | **3/3 EXACT** | `+18.8%` 향상 (`rel_l2 <= 5.7e-7`) |
| Opt G2 (퓨전 `post_norm+add+rms_norm` + 디코드 HIP Graph) | `post_eps=1e-8`/`next_eps=1e-5` 분리 퓨전 (-208 런치) + 52층 전체 `hipGraphExec_t` 단일 런치 | `26.1` (`pp6`) | **`25.97`** (`26.02 / 25.98 / 25.92`) | **3/3 EXACT** | 런치 오버헤드 제거 후에도 `38.5 ms` → 병목 97%가 양자화 GEMV ALU/LUT임을 확인 |
| *(실패 기록)* 순수 F32 활성 + LDS-LUT 마이크로벤치 | `Q8_1` 없이 F32 활성 + LDS LUT만으로 `46.7 tok/s` 돌파 시도 | — | 최대 `~38–40` (431.6 GB/s 한계) | — | RDNA4 FP32 VALU 한계로 `46.7 tok/s` 불가 → `Q8_1` (`sudot4`) 전환 확정 |
| Opt G3 (`Q8_1` + RDNA4 `sudot4` + LDS-LUT + 8-wave/WG + 퓨전 QKVG/Attention-Gate/FFN-SwiGLU + `RP2_IQ1`) | 전 13종 `Q8_1` `sudot4`, `IQ1_S`/`IQ1_M` 무손실 100B 리팩(`RP2_IQ1`), `Q3_K` 2-row/wave, 단일 런치 QKVG / Split-K Attn+Gate→Q8_1 / FFN SwiGLU, 1024t 레지스터 캐시 `post_norm_q8` | `25.1` | `44.90` (`45.03 / 45.00 / 44.67`) | 2/3 EXACT (`ko` diff@191) | `block=256`(8 waves/WG)이 `block=128` 대비 cold DRAM 2.02배; `IQ1` 리팩으로 `269→477 GB/s` |
| *(실패 기록)* 다중 스트림 HIP Graph fork/join | HIP Graph 내부 `hipEventRecord` + `hipStreamWaitEvent`로 Q/K/V/Gate 병렬화 | — | `22.12` (`42.89 → 22.12`, **-48%**) | — | ROCm HIP Graph 교차 스트림 AQL 배리어 오버헤드 → 즉시 원복 |
| *(실패 기록)* 16 KB `iq1s_grid` LDS 복사 / `IQ2`/`Q3_K` 116B 리팩(`RP3`) / Zero-LDS sign / `KSPLIT=2` / 16-lane-per-SB / 코얼레싱 LDS 프리로드 / 전 타입 `2rpw` / `4rpw` FFN | `IQ1` 16KB LDS(`269→210 GB/s`), `RP3`(+500MB DRAM 증가, `43.54→42.79`), Zero-LDS+KSPLIT=2(`43.58→41.12`), 16-lane(`372 vs 414 GB/s`), 전 타입 `2rpw`(`44.36→42.01`) | — | 모두 하락 | — | RDNA4 cold DRAM에서는 `IQ1`만 리팩, `Q3_K`만 `2rpw`, 나머지는 `8w 1rpw` + 소형 LDS LUT가 최적 |
| Opt G4 (`int2` 벡터화 QKVG + 단일 `xq` 루프 FFN SwiGLU + `Q3_K` 2rpw Up + 256t `quantize_q8_1`) | QKVG `eval_row_q8_1_uniform` 벡터화, 동종 FFN `w_gate`+`w_up` 단일 `ib` 루프 퓨전, `Q3_K` Up 2-row/wave | `25.1` | `45.45` (`45.47 / 45.52 / 45.37`) | 2/3 EXACT (`ko` diff@191) | `xq` 이중 로드 및 `Q3_K` 곱셈 제거로 `+0.55 tok/s` |
| **Opt G5 (4-superblock/wave, 1-lane=32-elem `dot_sb32_q8_1`)** | `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`IQ4_XS`/`Q4_K`를 8-lane/SB(4 SB/wave)로 전환: `sc`/`qh`/`aux` 중복 로드 4배 제거, 32원소 정수 `int32` 누적 후 FMA 1회, `int2` 정렬 로드 | `25.0` | **`49.02`** (`49.03 / 49.04 / 48.99`) | **3/4 EXACT** (`ko`/`code`/`check_ko` 256/256 EXACT; `en` diff@36, F32 마진 `0.0809` `11742=3.5816` vs `25=3.5007` Q8_1 정밀도 동률) | `IQ4_XS` `output.weight`(714MB cold DRAM) **700.0 GB/s** 달성 (측정 한계 698.4 GB/s의 100%) |
| Opt G6 (Wave32 `dequantize_row_f16` + RDNA4 WMMA 프리필) | 전 13종+`RP2_IQ1` 병렬 F16 역양자화(`w_f16_scratch` 253 MiB) + 기존 `64×128×64` WMMA (`chunk=1536`) | `pp643=976.7`, `pp2638=824.0` | `49.07` (`49.12 / 49.10 / 49.00`) | **3/3 EXACT** | 역양자화는 `93.5 ms`(590 GB/s)로 빠르나, `pp2638`에서 스칼라 어텐션(`1,028.6 ms`)과 `64×128` WMMA(`68–72 TFLOPS`)가 병목 |
| *(실패 기록)* 이중 버퍼 `128×128×32` WMMA (`40 KB` LDS) | `s_a[2]`/`s_b[2]` 40 KB LDS + `4×2` WMMA (1 WG/CU 점유율 하락) | `pp643=804.8`, `pp2638=936.0` | `49.08` | 2/3 EXACT | 40 KB LDS로 CU당 1 WG 제한되어 WMMA `475→660 ms` 하락; 반면 함께 넣은 **WMMA FlashAttention-2**가 어텐션을 `1,028.6→106.1 ms` (**9.7배**) 단축 |
| **Opt G7 (115 TFLOPS `128×128×64` 인터리브 프리페치 WMMA + WMMA FlashAttention-2 + F16 직출력 퓨전 `post_norm`/`SwiGLU`/`sigmoid` + 단일 청크 `3072`)** | `2×4` WMMA(256t, 36 KB LDS, 2 WG/CU) + `ks` 루프 내 다음 K 프리페치 인터리빙 + 적응형 L3 타일 스위즐(`X≤48MB` 전체 M열, 초과 시 `GM=8`) + `post_norm_add_rms_norm_eps_to_f16` / `swiglu_to_f16` / `sigmoid_elem_gate_to_f16` + `chunk=3072` | **`pp643=1,228.2`**, **`pp2638=1,540.0`** | **`49.10`** (`49.14 / 49.16 / 48.99`) | **2/3 EXACT** (`ko`/`code` 256/256 EXACT, `en` diff@212 FP16 동률) | — |
| **Stage 1 — DFlash-2 + Suffix 기준선** | 5층 양방향 DFlash-2 + 랭크-256 호스트 RAM 마르코프 셀렉터 + `SuffixDrafter` + `Q8_1` 소배치 검증(`M=1..16`) | `pp24=106.4` | `ko=8.67 / en=12.35 / code=32.29` (라운드 `~255 ms`) | **3/3 무손실** (`en` 256/256, `ko` diff@191, `code` diff@206) | 마르코프 셀렉터에 `logit_scale`/`softcap`을 적용해 `mtp`가 낮았던 1줄 버그 수정 후 `code mtp 5.31→8.23` |
| **Stage 2 — `+0 B` VRAM `Tile16` 리팩 + RDNA4 FP16 `WMMA16` 검증 커널** | 16행 코얼레싱 전치 `Tile16`(`+0 B` VRAM) + 슈퍼블록/서브블록 헤더 호이스팅 + 이중버퍼 LDS `s_x[2][16×264]` + `v_wmma_f32_16x16x16_f16` + Split-K + `dequantize_tile16_row_f16` | `pp643=1,260`, `pp2638=1,469` | `ko=27.62 / en=34.26 / code=121.83` (`verify=43.9 ms`) | **3/3 256/256 EXACT** (F32 정답지 대비 오차 0건!) | 전 13종 양자화 `rel_l2 <= 3.6e-4`, `IQ4_XS` `output.weight` `580 GB/s`, `Q4_K` `359 GB/s`, `IQ3_S`/`IQ3_XXS` `331 GB/s` |
| *(실패 기록)* 단일버퍼 `8.25 KB` LDS + `__hmul2` 팩드 FP16 스케일링 | `s_x[16×264]` 단일버퍼(`__launch_bounds__(256,3)`) + `__hmul2` 시도 | — | `verify 40.42 → 41.03 ms` (하락) | 3/3 EXACT (`rel_l2` `2.6e-4→3.6e-4`) | 슈퍼블록당 `__syncthreads()` 2회 증가 + `__hmul2`가 `IQ3_XXS` `331→285 GB/s` 하락 → 원복 |
| *(실패 기록)* Zero-LDS 부호비트 XOR (`flip_sign_if`) | `s_xor`/`s_add` LDS 테이블 제거 후 8회 스칼라 비트 시프트/XOR 시도 | — | `verify 40.42 → 43.28 ms` (하락) | 3/3 EXACT | `s_xor`/`s_add` 2회 LDS 로드보다 스칼라 시프트/XOR 8회가 VALU 비용 더 큼 (`IQ3_XXS` `331→267 GB/s`) → 원복 |
| **Stage 3 — Verify-16 & DFlash-2 HIP Graph + 1-패스 `topk16` + GPU 마르코프 게이트** | 52층 Verify-16 및 5층 DFlash-2 전체 `hipGraphExec_t` 캡처 + 1-패스 스레드당 Top-4 `topk16`(`15ms→0.08ms`) + `selector_hidden` GPU F16 WMMA(`8ms→0.02ms`) | `pp643=1,260`, `pp2638=1,469` | **raw 3종: `ko=47.00 / en=68.42 / code=168.87`** (`propose=5.64ms`, `verify=40.42ms`, `ingest=0.51ms`, 총 `46.6ms/라운드`) | **3/3 256/256 EXACT** (F32 정답지 대비 **불일치 0건**) | `propose` `27.6→5.64 ms`(**4.9배** 단축), `code` `168.87 tok/s` 달성 |

## 드래프트 ON F32 정답지 일치 검증 (`glimmer_golden.json`, `M=16` FP16 WMMA16)
- `ko` (24토큰): **256/256 EXACT** (불일치 0건)
- `en` (15토큰): **256/256 EXACT** (불일치 0건)
- `code` (20토큰): **256/256 EXACT** (불일치 0건)
> FP16 활성화 기반 `WMMA16` 검증은 `Q8_1` 활성화 양자화 오차가 없어 3종 모두 F32 정답지와 단 한 토큰도 갈리지 않았습니다.

## 5회 반복 측정 (드래프트 OFF / ON)

- **프롬프트**: 한국어(`ko`), 영어(`en`), 코드(`code`) 3종을 각각 256토큰 greedy로 분리 측정. 프리필은 `pp643`·`pp2638`. 5회 평균 ± 표본 표준편차.

### 1. 드래프트 OFF (5회 평균 ± 표준편차)

| 항목 | `swik` (`tok/s`) |
|---|---:|
| 답변 `ko` (`tg256`) | `47.76 ± 0.36` |
| 답변 `en` (`tg256`) | `45.99 ± 2.21` |
| 답변 `code` (`tg256`) | `46.78 ± 2.06` |
| 읽기 `pp643` (`chunk=1536`) | `1,313.82 ± 2.31` |
| 읽기 `pp643` (`chunk=3072`) | `1,310.68 ± 5.76` |
| 읽기 `pp2638` (`chunk=1536`) | `1,461.86 ± 1.69` |
| 읽기 `pp2638` (`chunk=3072`) | `1,531.06 ± 2.01` |

### 2. 드래프트 ON (5회 평균 ± 표준편차, 동일 BOS 포함 토큰 ID `ko=165 / en=156 / code=161`, EOS 중단 활성, 생성 256토큰)

| 항목 | `swik` (`tok/s`, `mtp`, `ms/라운드`) |
|---|---:|
| 답변 `ko` (`tg256`) | `37.50 ± 0.15` (`mtp=1.81`, `48.23 ms/r`) |
| 답변 `en` (`tg256`) | `56.67 ± 0.22` (`mtp=2.68`, `47.37 ms/r`) |
| 답변 `code` (`tg256`) | `77.63 ± 0.28` (`mtp=3.70`, `47.61 ms/r`) |
| 읽기 `pp643` (`chunk=1536`) | `1,270.20 ± 0.90` |
| 읽기 `pp643` (`chunk=3072`) | `1,260.38 ± 9.38` |
| 읽기 `pp2638` (`chunk=1536`) | `1,400.36 ± 1.01` |
| 읽기 `pp2638` (`chunk=3072`) | `1,470.60 ± 2.54` |

---

## RDNA4 ISA 최적화 실험 (`verify-16` 스케줄링 & 프리필 IU8 WMMA)

AMD RDNA4 ISA 문서 기반으로 두 가지 최적화를 순서대로 적용·검증했습니다.

### 1. 16토큰 검증(`matmul_quant_wmma16`) `s_setprio` + 로드 순서 재배치 → **느려져서 롤백**

- **시도**: `hip/quant_wmma16.hip`의 16토큰 검증 커널에 `__builtin_amdgcn_s_setprio(1)/(0)`과 1-step-ahead LDS 프리페치 + 글로벌 `X` 로드 인터리빙 적용.
- **결과 (라운드당 ms, 5회 평균)**:
  - 변경 전: `verify = 40.77 ms`, `propose = 5.91 ms`, `ingest = 0.53 ms`, 합계 **`47.21 ms`**
  - 변경 후: `verify = 41.47 ms` (**+0.70 ms 악화**), `propose = 5.71 ms`, 합계 **`47.70 ms`**
  - `Q2_K` (`325.8 → 356.1 GB/s`), `Q4_K` (`347.6 → 356.1 GB/s`), `IQ4_XS` (`586.2 → 594.7 GB/s`)는 소폭 개선됐으나, 비중이 큰 `IQ3_XXS` (`324.8 → 314.5 GB/s`), `IQ3_S` (`303.2 → 287.4 GB/s`), `IQ2_XXS` (`245.0 → 232.9 GB/s`), `Q3_K` (`296.4 → 284.1 GB/s`)가 VGPR 압력 증가로 하락.
- **결론**: `verify-16`은 WMMA 발행 지연이 아니라 역양자화 VALU + LUT LDS 대역폭 병목이므로 변경을 롤백.

### 2. 프리필 IU8 WMMA (`v_wmma_i32_16x16x16_iu8`, 8 cycles vs FP16 16 cycles) → **적용 (+12.4% ~ +15.0%)**

- **단일 행렬곱 마이크로벤치마크 (`N=19968, K=6656`, RX 9070 `gfx1201`)**:
  - `M=643`: FP16 (`BK=64`) `1.886 ms` (`90.6 TFLOPS`) → IU8 (`BK=128`) **`1.090 ms` (`156.8 TOPS`, `1.73×`)**
  - `M=2638`: FP16 (`BK=64`) `6.183 ms` (`113.4 TFLOPS`) → IU8 (`BK=128`) **`3.749 ms` (`187.0 TOPS`, `1.65×`)**
- **Glimmer 1.5 전체 프리필 통합 (`per-256-block` 스케일링, `128×64×128`, 0 spill / 8 waves/SIMD)**:
  - GGML 256-원소 슈퍼블록과 일치하는 `per-256-block int8` 역양자화(`dequantize_row_i8_blk256` / `dequantize_tile16_row_i8_blk256`)를 적용해 기존 `w_f16_scratch`를 재사용(추가 가중치 VRAM 0 B, DRAM 쓰기 절반).
  - 초기 `128×128×128` 타일은 `facc[2][4]` + `iacc[2][4]`로 256 VGPR 상한을 넘어 `84 B/lane` 스크래치 스필이 발생(`pp2638 = 1,714 tok/s`)했으나, `128×64×128` (`2×2` 타일/웨이브, LDS `27.75 KB`)로 조정해 **184 VGPR / 0 spill / 8 waves/SIMD** 달성.
- **F32 정답지(`glimmer_golden.json`) 일치 확인**:
  - `ko`, `code`, `pp643` 프리필 직후 top-1 100% 일치 (Layer 1 은닉상태 상대 L2 `0.0085~0.0088`).
  - 256토큰 생성 중 갈린 지점은 모두 F32 기준 1·2등 로짓 격차가 극히 작은 접전 자리:
    - `ko` step 36 (`Draft ON`): `102765 (14.419)` vs `24810 (14.358)` — **`margin12 = 0.0610`**
    - `ko` step 134 (`Draft OFF`): `37748 (15.837)` vs `102765 (15.738)` — **`margin12 = 0.0995`**
    - `code` step 206 (`255/256` 일치): `2799 (11.041)` vs `1289 (10.893)` — **`margin12 = 0.1472`**
- **전체 프리필 속도 전후 비교 (`SWIK_PREFILL_FP16=1` vs 기본 IU8)**:

| 항목 | FP16 WMMA (`tok/s`) | IU8 WMMA (`tok/s`) | 향상률 | 메모 |
|---|---:|---:|---:|---|
| **`pp643` Draft OFF** | `1,231.1` (`0.522 s`) | **`1,415.4`** (`0.454 s`) | **`+15.0%`** | |
| **`pp643` Draft ON (`Tile16`)** | `1,195.1` (`0.538 s`) | **`1,358.6`** (`0.473 s`) | **`+13.7%`** | |
| **`pp2638` (`chunk=1536`) Draft OFF** | `1,471.7` (`1.793 s`) | **`1,674.0`** (`1.576 s`) | **`+13.7%`** | — |
| **`pp2638` (`chunk=3072`) Draft OFF** | `1,539.1` (`1.714 s`) | **`1,743.6`** (`1.513 s`) | **`+13.3%`** | `deq 94.6→86.5 ms`, `wmma 1384.6→1182.4 ms` |
| **`pp2638` (`chunk=3072`) Draft ON (`Tile16`)** | `1,475.3` (`1.788 s`) | **`1,658.7`** (`1.590 s`) | **`+12.4%`** | — |

### 3. 프리필 병목 프로파일링 및 추가 최적화 (`128×128×128` 0-spill + `to_i8` 융합) → **`pp2638 = 2,194 tok/s` (+42.6%)**

- **세부 단계별 프로파일 (`pp2638`, `1,504.4 ms`)**:
  - `wmma = 1,181.7 ms` (78.5%: `ffn_gu=640.1`, `ffn_dn=322.6`, `qkvg=151.0`, `out=67.9`)
  - `other = 142.2 ms` (9.5%: `swiglu=41.7`, `pnorm=41.3`, `qx=27.6`, `qk_rope=19.7`, `sig=11.0`)
  - `attn = 94.2 ms` (6.3%), `deq = 86.3 ms` (5.7%)
- **최적화**:
  1. `ks` 루프 `#pragma unroll 1` + `pa/pb` 프리페치로 **0-spill `128×128×128` (`212 VGPR / 0 spill`, `174.4 TOPS`)** 구현 후 `M>=1024, N>=2048`에 적용 → `wmma 1,181.7 → 895.9 ms` (`-285.8 ms`, FP16 대비 **`1.55×`**).
  2. `swiglu`, `sigmoid_elem_gate`, `post_norm_add_rms_norm`이 중간 F16을 거치지 않고 **직접 `per-256-block int8 + scale`로 출력**하도록 융합 → `qx 27.6 → 0.0 ms`, `other 142.2 → 108.3 ms` (`-33.9 ms`).
- **643토큰 전체 자리 F32 대비 1등 일치율**:
  - FP16 (`SWIK_PREFILL_FP16=1`): **`643/643 (100.00%)`**
  - IU8 (직접 융합 전): `641/643 (99.69%)` → **IU8 (F32→i8 직접 융합 후): `643/643 (100.00%)`**
- **최종 프리필 속도 (`SWIK_PREFILL_FP16=1` vs 최적화된 IU8)**:
  - `pp643` Draft OFF: `1,231.1 → 1,432.9 tok/s` (**`+16.4%`**)
  - `pp643` Draft ON: `1,195.1 → 1,375.1 tok/s` (**`+15.1%`**)
  - `pp2638` (`chunk=1536`) Draft OFF: `1,471.7 → 2,061.3 tok/s` (**`+40.1%`**)
  - `pp2638` (`chunk=3072`) Draft OFF: `1,539.1 → 2,194.4 tok/s` (**`+42.6%`**)
  - `pp2638` (`chunk=3072`) Draft ON: `1,475.3 → 2,061.5 tok/s` (**`+39.7%`**)

### 4. `rocprofv3` PMC 분석 및 16토큰 검증 IU8 WMMA (`matmul_quant_wmma16_i8`) → **적용 (`-5.8 ms/라운드`)**

- **하드웨어 카운터(`rocprofv3`) 핵심 진단**:
  - `IQ3_S` (18.5%), `IQ3_XXS` (16.6%), `IQ2_S` (15.7%), `IQ2_XS` (4.1%), `IQ2_XXS` (2.8%) = 전체 검증 시간의 **57.7%**: `VALUBusy = 154~200`, `LDSBankConflict = 24.6~30.6`, `MemUnitBusy = 85~90%`.
  - `Q3_K` (7.4%), `Q2_K` (4.9%): `LDSBankConflict = 0`, `VALUBusy = 184~228`, `WAVE_ISSUE_WAIT = 12~22%` (순수 VALU 연산 병목).
  - `Q4_K` (9.8%), `IQ4_XS` (9.6%), `Q8_0` (4.4%): `LDSBankConflict = 0`, `WAVE_DEP_WAIT = 90.6~92.2%` (메모리 대역폭/지연 병목).
- **IU8 WMMA16 구현 (`hip/quant_wmma16.hip`)**:
  - 14종 양자화 전체의 정수 코드를 `int8 → float → fp16` 변환 없이 8사이클 `v_wmma_i32_16x16x16_iu8`에 직접 공급 (`Q4_K`/`Q2_K`는 부호 없는 가중치 + `x_sum16` 보정, `RP2_IQ1`/`IQ1_*`는 ×8 정확 정수화).
  - `s_x` LDS 및 DRAM 트래픽 절반(`16.9 KB → 8.7 KB`). `SWIK_VERIFY_FP16=1`로 FP16 전환 가능.
- **FP16 WMMA16 vs IU8 WMMA16 비교 (`glimmer_run`, 256토큰)**:

| 프롬프트 | FP16 WMMA16 (`tok/s`, `mtp`, `ms/r`) | IU8 WMMA16 (`tok/s`, `mtp`, `ms/r`) | 라운드 시간 변화 |
|---|---|---|---|
| **`ko`** | `48.91 tok/s` (`mtp=2.26`, `46.14 ms/r`) | **`52.47 tok/s`** (`mtp=2.11`, **`40.17 ms/r`**) | **`-5.97 ms/r (-12.9%)`** |
| **`en`** | `67.68 tok/s` (`mtp=3.15`, `46.52 ms/r`) | **`67.99 tok/s`** (`mtp=2.77`, **`40.76 ms/r`**) | **`-5.76 ms/r (-12.4%)`** |
| **`code`** | `165.57 tok/s` (`mtp=7.73`, `46.67 ms/r`) | **`188.13 tok/s`** (`mtp=7.73`, **`41.06 ms/r`**) | **`-5.61 ms/r (-12.0%)`** |

### 5. Teacher-Forcing 채택률 검증, 단계별 프로파일, 추가 검증 최적화 및 5회 재측정

- **동일 정답 문장 강제 추종 (`SWIK_TEACHER_FORCE`, DFlash-2 단독, 256토큰)**:
  - `ko`: FP16 `139/1729 (2.20 tok/r)` · IU8 `140/1714 (2.22 tok/r)` · Q8_1 `139/1729 (2.20 tok/r)`
  - `en`: FP16 `175/1176 (3.19 tok/r)` · IU8 `174/1191 (3.15 tok/r)` · Q8_1 `174/1191 (3.15 tok/r)`
  - `code`: FP16 `223/470 (7.97 tok/r)` · IU8 `222/485 (7.73 tok/r)` · Q8_1 `224/455 (8.23 tok/r)`
  - **결론**: 세 경로 모두 동일 문장에서 채택률이 ±1토큰 이내로 일치 → **드래프터 탭 버그 없음**.
- **`swik` IU8 검증 추가 최적화 (`out_sum16` 융합 + `Q8_0` `nsk` 상한 해제)**:
  - `post_norm_qx + swiglu_qx + sig_gate_qx`: `3.97 ms → 2.67 ms` (`-1.30 ms`)
  - `Q8_0` (`attn_k`/`attn_v`, `N=512`): `nsk` 상한 `8 → 26` 해제로 `2.70 ms → 2.28 ms` (`-0.42 ms`)
  - 라운드 분해 (`code`, HIP Graph): `propose=5.44 ms`, `verify=34.11 ms`, `ingest=0.52 ms`, 합계 **`40.07 ms/r`** (`192.81 tok/s`).
- **동일 조건 5회 재측정 (IU8 검증, BOS 포함 `ko=165 / en=156 / code=161`, `--stop-eos`, 생성 256토큰)**:

| 프롬프트 | 이전 FP16 검증 (`tok/s`, `mtp`, `ms/r`) | **현재 IU8 검증 (`tok/s`, `mtp`, `ms/r`)** |
|---|---|---|
| **한국어 (`ko`)** | `37.50 ± 0.15` (`1.81`, `48.23 ms/r`) | **`41.89 ± 0.09`** (`1.74`, **`41.70 ± 0.09 ms/r`**) |
| **영어 (`en`)** | `56.67 ± 0.22` (`2.68`, `47.37 ms/r`) | **`70.05 ± 0.23`** (`2.77`, **`39.57 ± 0.13 ms/r`**) |
| **코드 (`code`)** | `77.63 ± 0.28` (`3.70`, `47.61 ms/r`) | **`90.67 ± 0.04`** (`3.64`, **`40.17 ± 0.02 ms/r`**) |

---

## 추측 디코딩 고도화 (1단계: 15노드 나무 초안)

- **구현**: DFlash-2 Top-16 로짓 + 마르코프 전이 점수의 log-softmax 누적 확률로 best-first 15노드 트리(루트 1 + 트리 15 = 16토큰)를 생성(`src/dflash.rs` `propose_tree`)하고, 트리 깊이별 RoPE(`rope_norm_tree_dev_f32`) + GQA 8헤드 LDS KV 공유 트리 어텐션(`attention_tree_d128_kernel`) + 분기 채택 시 KV/탭 in-place 압축(`compact_kv_rows_f32` / `compact_rows_f32`)을 적용. `--no-tree`로 기존 한 줄 체인 유지.
- **정확도**: `ko`/`en`/`code` 3종 모두 `tree == linear` **256/256 (100% 일치)**.
- **추가 최적화**: 트리 어텐션의 LDS KV 타일을 8 → 32 위치(`KCHUNK=32`)로 키워 청크당 `__syncthreads()` 수를 4배 줄였다. 5회 재측정은 `ko 2.34 tok/r · 42.02 ms/r · 55.68 tok/s`, `en 3.40 · 41.03 · 82.87`, `code 4.46 · 42.54 · 105.17` (`tree == linear` 256/256).
- **속도 및 한 바퀴당 토큰 수 (`ko=165 / en=156 / code=161`, `--stop-eos`, 256토큰)**:

| 프롬프트 | 한 줄 체인 (`--no-tree`) | **15노드 나무 초안 (기본값)** | `mtp` 변화 | `tok/s` 변화 |
|---|---|---|---|---|
| **한국어 (`ko`)** | `1.93 tok/r` · `42.32 ms/r` · `45.65 tok/s` | **`2.34 tok/r`** · `42.13 ms/r` · **`55.53 tok/s`** | **`+21.2%`** | **`+21.6%`** |
| **영어 (`en`)** | `2.87 tok/r` · `41.21 ms/r` · `69.52 tok/s` | **`3.40 tok/r`** · `41.17 ms/r` · **`82.59 tok/s`** | **`+18.5%`** | **`+18.8%`** |
| **코드 (`code`)** | `3.30 tok/r` · `42.44 ms/r` · `78.04 tok/s` | **`4.46 tok/r`** · `42.81 ms/r` · **`104.49 tok/s`** | **`+35.2%`** | **`+33.9%`** |

### 트리 어텐션 KV 공유 + `propose_tree` 단일 D2H 확인

- 15노드 트리 구현에서 트리 어텐션은 8 Q-head가 같은 KV-head를 한 WG에서 공유하고(8배 KV 재사용), `propose_tree`는 `run_propose_gpu`의 후보/점수/게이트를 한 번만 D2H한다. 이 수정 뒤 한 바퀴 시간은 선형 체인과 사실상 같아졌다.
- 5회 측정(동일 `ko=165 / en=156 / code=161`, `--stop-eos`, 256토큰):

| 프롬프트 | `--no-tree` (`tok/r` · `ms/r` · `tok/s`) | 나무 초안 (`tok/r` · `ms/r` · `tok/s`) | tree == linear |
|---|---|---|---|
| **한국어 (`ko`)** | `1.93` · `42.63` · `45.32` | **`2.34`** · **`42.34`** · **`55.26`** | `256/256` |
| **영어 (`en`)** | `2.87` · `41.52` · `69.00` | **`3.40`** · **`41.40`** · **`82.14`** | `256/256` |
| **코드 (`code`)** | `3.30` · `42.95` · `77.11` | **`4.46`** · **`43.02`** · **`103.98`** | `256/256` |

---

## IQ3_S 제로-LUT 재배치 (선별 적용)

- **배경**: `rocprofv3` 카운터에서 검증 시간의 41%가 `IQ2_S`/`IQ3_S`/`IQ3_XXS` 행렬이었고 `LDSBankConflict`가 컸다. LUT 대신 4비트 코드를 바로 읽는 재배치를 시도했다.
- **구현**: `hip/quant_matmul.hip`의 `repack_quant_256_kernel`에 손실 없는 zero-LUT 타입을 추가하고, `hip/quant_wmma16.hip`의 Tile16 검증 커널이 `v_perm_b32`(AMD `__builtin_amdgcn_perm`)로 코드 -> int8을 직접 푼다.
  - `RP4_IQ3_S`: 110 → 134 B/256 (+24 B/256)
  - `RP4_IQ3_XXS`: 98 → 134 B/256 (+36 B/256)
  - `RP4_IQ2_S`: 82 → 138 B/256 (+56 B/256)
  - 재배치는 **기본값이 꺼져 있다**. 켜려면 `SWIK_REPACK_TYPES=IQ3S`를 지정하고, VRAM 예산은 `SWIK_REPACK_MIB`(기본 512 MiB)로 조절한다. `SWIK_REPACK_MIB=0`이면 완전히 꺼진다.
- **손실 없음 확인**: `tree + 재배치`, `--no-tree + 재배치`, `재배치 전(--no-tree)` 출력이 `ko`/`en`/`code` 모두 **256/256 EXACT**였다.
- **타입별 실측** (`WB=16` 검증 프로파일, pos=96, 400토큰 프롬프트):

| 재배치 타입 | 원본 (`ms`, `GB/s`) | 재배치 (`ms`, `GB/s`) | 전체 verify `ms` | 판정 |
|---|---:|---:|---:|---|
| `IQ3_S`만 | `6.19 ms`, `387 GB/s` | **`6.01 ms`, `486 GB/s`** | `38.14 → 37.98` | **채택** |
| `IQ3_XXS`만 | `5.65 ms`, `378 GB/s` | `5.90 ms`, `452 GB/s` | `38.14 → 38.62` | 폐기 (바이트 증가가 더 큼) |
| `IQ2_S`만 | `5.33 ms`, `294 GB/s` | `5.64 ms`, `373 GB/s` | `38.14 → 38.48` | 폐기 (바이트 증가가 더 큼) |
| 세 타입 모두 | `17.17 ms` | `17.42 ms` | `38.14 → 38.53` | 폐기 |

- **결론**: LUT 충돌은 실제로 줄어 대역폭은 `IQ3_S 387→486 GB/s`, `IQ3_XXS 378→452 GB/s`, `IQ2_S 294→373 GB/s`로 올랐지만, 재배치 블록이 원본보다 큰 탓에 `IQ3_S`만 순이득이 났다. 그래서 기본값은 끄고, `SWIK_REPACK_TYPES=IQ3S`로만 켤 수 있게 남겼다. 나머지는 과거 실험을 위해 `SWIK_REPACK_TYPES=IQ2S,IQ3XXS`로 켤 수 있다.
- **IQ3_S 재배치만 적용한 5회 측정** (GPU VRAM을 비우고 `ko`/`en`/`code` 5회씩, 256토큰, `--stop-eos`):

| 프롬프트 | 재배치 전 tree (`tok/r` · `ms/r` · `tok/s`) | **IQ3_S 재배치 tree** (`tok/r` · `ms/r` · `tok/s`) | 개선 |
|---|---|---|---|
| **한국어 (`ko`)** | `2.34` · `42.34` · `55.26` | **`2.34` · `41.77` · `56.01`** | **`-0.57 ms/r`** |
| **영어 (`en`)** | `3.40` · `41.40` · `82.14` | **`3.40` · `40.69` · `83.56`** | **`-0.71 ms/r`** |
| **코드 (`code`)** | `4.46` · `43.02` · `103.98` | **`4.46` · `42.40` · `105.53`** | **`-0.62 ms/r`** |

- VRAM 추가 사용: **+498.5 MiB (0.49 GiB)**, 65개 `IQ3_S` 행렬. `--no-tree`도 같은 실행에서 `1.93/2.87/3.30 tok/r`, `42.19/40.86/42.23 ms/r`, `45.79/70.12/78.42 tok/s`.
- **최종 통합 5회 측정** (트리 어텐션 `KCHUNK=32` + `IQ3_S` 재배치, 평균 ± 표본 표준편차):

| 프롬프트 | 최종 tree (`tok/r` · `ms/r` · `tok/s`) | 최종 `--no-tree` (`tok/r` · `ms/r` · `tok/s`) |
|---|---|---|
| **한국어 (`ko`)** | **`2.34` · `42.01 ± 0.20` · `55.69 ± 0.27`** | `1.93` · `41.92 ± 0.39` · `46.08 ± 0.44` |
| **영어 (`en`)** | **`3.40` · `40.96 ± 0.20` · `83.02 ± 0.39`** | `2.87` · `41.04 ± 0.13` · `69.82 ± 0.22` |
| **코드 (`code`)** | **`4.46` · `42.29 ± 0.37` · `105.79 ± 0.92`** | `3.30` · `42.45 ± 1.07` · `78.06 ± 1.91` |

- `KCHUNK=32` 단독 효과는 5회 측정에서 `42.02/41.03/42.54 ms/r`로 이전 `42.34/41.40/43.02 ms/r` 대비 소폭 빨랐지만, 실행 간 편차와 비슷한 수준이었다. 통합 상태에서도 정확도는 `tree`, `--no-tree`, 재배치 전 기준 출력 모두 `ko`/`en`/`code` **256/256 EXACT**.
- 위 최종 통합 표는 재배치를 켠 상태다. 기본값(재배치 off)은 `KCHUNK=32`만 적용되어 `ko`/`en`/`code` `42.02/41.03/42.54 ms/r`, `55.68/82.87/105.17 tok/s`였다.

---

## 공식 파일 재측정 (2026-12-28)

README의 숫자는 이 표입니다. 위의 기록은 Abliterated 파일과 예전 초안 파일로 잰 것이라 값이 다릅니다.

- **파일**: ISTA-DASLab의 `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf`와 `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`
- **조건**: RX 9070, `glimmer_run`, 같은 토큰 ID(`ko=165 / en=156 / code=161`), greedy, 256토큰, `--stop-eos`, 5회 평균 ± 표본 표준편차

| 프롬프트 | 초안 켬 (`tok/s`, 바퀴당 토큰) | 초안 끔 (`tok/s`) |
|---|---:|---:|
| 한국어 | `49.38 ± 0.23` (`2.07`) | `47.96 ± 0.43` |
| 영어 | `70.89 ± 0.29` (`2.95`) | `47.98 ± 0.35` |
| 코드 | `84.30 ± 0.73` (`3.54`) | `48.20 ± 0.02` |

- **프리필**: 2,638토큰, 초안 끔, 기본 설정: `2,152.82 ± 48.70 tok/s`
- 새 초안 파일은 `attn_conv_proj`, `ffn_conv_proj`가 BF16이라 올릴 때 Q8_0으로 바꿉니다. 같은 초안의 Q8_0 판과 채택률이 사실상 같았습니다.

## Strata gap 최적화 (2026-12-28, 브랜치 `perf/strata-gap`)

공식 new+new(`Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf`), 같은 토큰 ID, greedy 256토큰, `--stop-eos`, 3회 평균. 위 공식 파일 표(5회 평균) 이후의 커밋별 결과입니다.

| 단계 | 커밋 | tok/s ko | en | code | verify ms/r ko | en | code |
|---|---|---:|---:|---:|---:|---:|---:|
| Tile16 기준선 | — | 49.39 | 71.08 | 84.96 | 35.21 | 34.80 | 35.18 |
| IL verify 레이아웃 | `65d24a7` | 51.36 | 73.40 | 88.06 | 33.65 | 33.51 | 33.74 |
| + FFN gate/up 융합 (416개 전부 IL) | `fb16782` | 52.36 | 75.10 | 90.01 | 32.87 | 32.62 | 32.85 |
| + tree attention permlane | `8c57d01` | **53.42** | **76.64** | **91.51** | **32.15** | **31.92** | **32.21** |

- **일치**: tree/linear `ko`/`en`/`code` 256토큰 모두 기준선과 100% 일치. IL/융합 단계에서 짧은 프롬프트(`m<16` tail)와 old 모델의 IL on/off 토큰도 exact 확인. `test_il`은 12개 exec type의 IL↔Tile16 왕복과 IU8/FP16 WMMA `max_abs=0`을 통과.
- **IL**: 16행×256열 lane-contiguous 레이아웃으로 52층 416개 레이어 행렬을 같은 바이트 수로 재배치(상주 VRAM +0). `output.weight`와 드래프트는 Tile16 유지. 짧은 prefill(`m<16`)에서만 최대 54.5 MiB의 일시적 unpack scratch 사용.
- **융합**: `m=16` graph verify에서 **FFN gate/up**을 한 커널에서 실행해 두 번의 런치를 하나로 묶었습니다(두 경로 모두 split-K를 쓰지 않았습니다). QKVG 융합 코드도 있었지만, 이 모델은 `q_dim=4096`, `kv_dim=256`으로 `qkvg_blocks=68`인데 당시 가드가 `>=112`라서 실제로는 q/k/v/gate가 4개 따로 split-K로 실행됐습니다. 아래 `fb16782`의 개선은 IL 레이아웃과 FFN gate/up 융합에서 나온 것입니다. (2026-12-28 확인: 가드를 낮춰 QKVG를 실제로 묶으면 verify는 29.8ms까지 줄지만 split-K가 사라져 토큰이 달라져 이 단계에서는 채택하지 않았습니다. 이후 F32 기준 KL·top-1 검사로 판정해 기본으로 켰습니다. 아래 "QKVG 융합 채택과 품질 검사" 참고.)
- **tree attention**: dot reduction을 `ds_bpermute` 5단계에서 RDNA VALU `v_permlane16`/`v_permlanex16` 5단계로 교체. xor-16/8/4/2/1 합산 순서는 그대로라 bit-exact. `pos=288` profile 기준 tree attention `3.52 → 2.69 ms`(−24%), linear batch(`1.90 ms`)와의 격차 `1.62 → 0.79 ms`.
- **전체 개선**: Tile16 대비 verify `−2.9~3.1 ms/r`, tok/s `+7.7~8.2%`. 최종 `mtp`는 ko `2.07`, en `2.95`, code `3.54`(기준선과 동일).
- **폐기한 tree attention 변형**: prefix KV를 토큰 그룹(T=2/4)에서 공유(`4.04`/`4.52 ms`), head-group H=16(`3.82 ms`), 16-lane/query(`3.93 ms`), exp2 1회 분기(`3.76 ms`), 2-position prefetch(`3.62 ms`), `KCHUNK=64`(`6.80 ms`). WMMA linear attention으로 대체하면 code 53번째 토큰에서 parity가 깨져 채택하지 않음.
- **참고**: Strata는 tree speculation/tree attention, IL 레이아웃, 융합 dispatch의 MIT 라이선스 설계 참고이며 구현은 독립 작성(Strata 소스 복사 없음). `THIRD_PARTY.md` 참조. `v_permlane*`은 AMD RDNA/LLVM 컴파일러 intrinsic.

## PR #1 검증 커널 수정 반영 (2026-12-28)

공식 new+new, greedy 256토큰, `--stop-eos`. tok/s는 3회 평균(spec prof 없이), verify는 `SWIK_SPEC_PROF=1` 3회 평균. 최종 브랜치 `perf/strata-gap`의 코드 커밋은 `2fbd507`, `434a659`, `8dbe426`, `27272ab`이며 PR #1의 세 번째 커밋은 제외했습니다.

| 항목 | 기준선 `e82320d` | PR #1 반영 후 |
|---|---|---|
| tok/s ko / en / code | 53.42 / 76.64 / 91.51 | **54.87 / 78.16 / 93.69** |
| verify ms/r (tree) ko / en / code | 32.15 / 31.92 / 32.21 | **31.26 / 31.14 / 31.40** |
| verify ms/r (linear) ko / en / code | — | 31.44 / 31.03 / 31.41 |
| tree/linear parity | exact | **exact** |

- **적용**: PR #1 커밋 1 `2fbd507`(Tile16 IU8 `load_x_sb`의 `uint4` 임시변수를 `ext_vector_type(4)`로) + 같은 수정을 새 IL IU8 single/fused loader에 적용 `434a659`; PR #1 커밋 2 `8dbe426`(LDS 전용 `LDS_BARRIER`) + IL 커널 6개 배리어에 같은 적용 `27272ab`.
- **IQ2_S**: IL-on profile 총 `36.40 → 35.37 ms`, IQ2S `4.74 → 4.62 ms`(pos=161). IL-off profile 총 `37.96 → 36.99 ms`, IQ2S `5.12 → 4.95 ms`. 커밋 1 단독으로는 IL-on IQ2S가 `4.74 → 4.74 ms`로 변하지 않았고(IL-off만 `5.12 → 4.98 ms`), 새 IL 커널에 같은 임시변수 수정을 넣은 `434a659`에서 production 이득이 나왔습니다.
- **배리어**: tree/linear 출력은 exact로 변하지 않았습니다. IL fused 커널의 `global_inv` 24→0, single/F16 IL 커널 2→0. tree verify 시간은 noise 범위, linear는 소폭/neutral. 같은 `u32x4_t`를 F16 stage_x에 시도했으나 일부 F16 IL 타입의 VGPR이 급증(예: 47→136)해 원복.
- **제외**: PR #1 커밋 3(clang 23 WMMA cast)은 clang 21.1.8에서 `quant_wmma16.hip`·`matmul.hip` device object가 적용 전후 바이트 단위로 동일해 성능 이득이 없으므로 남기지 않았습니다(출력 parity는 exact).
- **검증**: `test_il` 12종 통과, tree/linear `ko`/`en`/`code` 256토큰 exact, `SWIK_VERIFY_IL=0` tree 3종도 exact.

## QKVG 융합 채택과 품질 검사 (2026-12-28)

QKVG를 한 커널로 묶으면 split-K가 사라져 합산 순서가 달라집니다. 토큰이 같은지만 보면 품질을 판단할 수 없어, F32 정답을 따라가며 KL과 top-1 일치율을 재는 `benchmarks/quality_eval.py`로 판정했습니다. 방법은 `benchmarks/README.md`에 있습니다.

- **조건**: 36프롬프트(ko/en/code 각 12개) × 16자리 = 576자리, F32 프리필 KV 고정, linear `m=16` verify.

| 모드 | KL(F32‖mode), 평균 ± 표본 표준편차 | top-1 일치 |
|---|---:|---:|
| IU8 (QKVG 끔) | `0.00098 ± 0.00149` | `99.65%` (2자리 불일치) |
| IU8 (QKVG 켬, 기본) | `0.00091 ± 0.00133` | `99.48%` (3자리 불일치) |

- **판정**: top-1 차이는 1자리이고 KL은 36개 중 23개에서 QKVG 쪽이 더 낮아, 품질 차이가 없다고 보고 기본으로 켰습니다. `SWIK_VERIFY_QKVG=0`으로 끌 수 있습니다.
- **속도** (같은 36프롬프트, 256토큰, EOS 중단 없음, 프롬프트당 1회): verify `31.46 → 30.06 ms/r`. 36개 모두에서 짧아졌습니다(평균 -1.41 ms). tok/s(`91.6 → 96.2`, 표본 표준편차 `18~23`)는 생성 내용에 따라 크게 흔들려 판단 기준으로 쓰지 않았습니다.
- **한계**: 한 프롬프트의 16자리는 서로 상관되어 있어 독립 표본은 36개에 가깝습니다. 답변의 첫 16토큰만 봤고, tree verify 경로는 직접 재지 않았습니다.
