<h1 align="center">swik</h1>

<h3 align="center">라데온 한 장으로 30B 모델을 빠르게.</h3>
<p align="center">RDNA 4만 보고 Rust와 HIP C++로 만든 LLM 엔진입니다.</p>

**진행 중:** Mistral 5 Nano(95B)를 16GB 그래픽카드에서 돌리는 작업. [nightly 최신 커밋 보기](https://github.com/SKY138m/swik/commits/nightly)

<p align="center">
  <a href="#속도">속도</a> · <a href="#모델">모델</a> · <a href="#설치"><b>설치</b></a> ·
  <a href="#그래픽카드">그래픽카드</a> · <a href="#옵션">옵션</a> · <a href="#문서">문서</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0ab887" alt="MIT 라이선스"></a>
  <img src="https://img.shields.io/badge/AMD-RDNA_4-ED1C24" alt="AMD RDNA 4">
  <img src="https://img.shields.io/badge/OS-Linux%20%7C%20Windows-FCC624" alt="Linux and Windows">
</p>

<p align="center"><sub><a href="README.md">English</a> · <b>한국어</b></sub></p>

## 속도

**RX 9070 (16GB, 메모리 2800MHz, 269W)** 한 장에서 Muse Glimmer 1.5 30B를 돌린
결과입니다.

| | 초당 토큰 |
| --- | ---: |
| **코드 쓰기** | **94** |
| **영어 쓰기** | **78** |
| **한국어 쓰기** | **55** |
| **질문 읽기** | **2,150** |

<sub>IQ3_XXS, DFlash-2 초안 모델 사용, greedy, 256토큰. 질문 읽기는 2,638토큰, 초안 모델 끔. [성능 메모](docs/speed.md)</sub>

## 모델

| 모델 | 파일 | 크기 |
| --- | --- | ---: |
| **Meta Muse Glimmer 1.5 30B** | GSQ-RCO IQ3\_XXS | 11.76GiB |
| **DFlash-2 초안 모델** (선택, 더 빨라짐) | `dflash-*.gguf` | 2GiB 미만 |

[Hugging Face에서 받기](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)

## 설치

Linux에서는 ROCm(`hipcc` 포함)과 Rust 1.85 이상이 필요합니다. Windows 11
x64에서는 AMD HIP SDK를 사용하며, 현재 상태와 전체 빌드 방법은
[Windows 문서](docs/windows.md)에 정리했습니다.

**1. 빌드**

```sh
git clone https://github.com/SKY138m/swik
cd swik
cargo build --release
```

**2. 모델 받기**

```sh
python3 -m venv .venv
.venv/bin/pip install -U huggingface_hub
.venv/bin/hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
  --include "*IQ3_XXS.gguf" --include "dflash-*" --local-dir models
```

**3. 물어보기**

```sh
./target/release/swik \
  --model models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --draft models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --prompt "파이썬으로 뱀 게임 만들어줘."
```

### Windows (HIP SDK, 실험적)

Windows 11 x64, AMD HIP SDK 7.2 이상(RDNA4 `gfx1200`/`gfx1201`), Rust MSVC
툴체인, Visual Studio Build Tools가 필요합니다. 설치 방법은
[HIP SDK for Windows](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/index.html)를
보세요.

```powershell
$env:HIP_PATH = "C:\Program Files\AMD\ROCm\7.2"
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
cargo build --release
```

기본 Rust 타깃이 MSVC 툴체인(`x86_64-pc-windows-msvc`)인지 확인합니다.

HIP SDK의 `amdhip64_*.dll`을 `target\release\swik.exe` 옆에 복사하거나 그
디렉터리를 `PATH`에 둔 뒤 실행합니다.

```powershell
.\target\release\swik.exe `
  --model models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf `
  --draft models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --prompt "파이썬으로 뱀 게임 만들어줘."
```

Windows 지원은 이 저장소에 구현되어 있습니다. 현재 상태와 알려진 한계,
검증 목록은 [docs/windows.md](docs/windows.md)를 보세요.

## 그래픽카드

| 그래픽카드 | 상태 |
| --- | --- |
| **RX 9070** | 사용 가능 (개발에 사용) |
| **RX 9070 XT 등 gfx1201 카드** | 사용 가능 |
| **RX 9060 XT 16 GB (gfx1200)** | 빌드 확인, 실행 전 |

RX 9070이 아닌 카드로 써 보셨다면 [어땠는지 알려 주세요](https://github.com/SKY138m/swik/issues).

## 옵션

| 옵션 | 하는 일 |
| --- | --- |
| `--draft <파일>` | 초안 모델로 답변을 더 빠르게 |
| `--system <글>` | 시스템 프롬프트 넣기 |
| `--device <번호>` | 쓸 그래픽카드 고르기 |
| `--reasoning <단계>` | 생각 길이: `low`, `medium`, `high`, `xhigh`(기본) |
| `--show-thinking` | 답변 전의 생각 과정 보기 |

나머지는 `swik --help`에 있습니다.

## 문서

[토큰 하나가 나오기까지](docs/flow.md) · [Glimmer 1.5 뜯어보기](docs/glimmer.md) · [성능 메모](docs/speed.md) · [실험 기록](docs/experiments.md) · [Windows](docs/windows.md) · [기여하기](CONTRIBUTING.md) · [버그 알리기](https://github.com/SKY138m/swik/issues)

## 감사

[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)(양자화 표와 형식), [Strata](https://github.com/Niko1221/Strata)(초안 생성과 커널 설계), [DFlash](https://github.com/z-lab/dflash)(초안 방식)의 작업을 바탕으로 했습니다. 무엇이 어디서 왔는지는 [제3자 고지](THIRD_PARTY.md)에 적었습니다.

---

[MIT 라이선스](LICENSE) · [제3자 고지](THIRD_PARTY.md)
