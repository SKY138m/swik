<h1 align="center">swik</h1>

<h3 align="center">A 30B model on one Radeon. Fast.</h3>
<p align="center">An LLM engine for RDNA 4, in Rust and HIP C++.</p>

<p align="center">
  <a href="#speed">Speed</a> · <a href="#models">Models</a> · <a href="#install"><b>Install</b></a> ·
  <a href="#hardware">Hardware</a> · <a href="#options">Options</a> · <a href="#docs">Docs</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-0ab887" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/AMD-RDNA_4-ED1C24" alt="AMD RDNA 4">
  <img src="https://img.shields.io/badge/OS-Linux-FCC624" alt="Linux">
</p>

<p align="center"><sub><b>English</b> · <a href="README.ko.md">한국어</a></sub></p>

## Speed

Muse Glimmer 1.5 30B on a single **RX 9070 (16 GB, memory 2800MHz, 269W)**:

| | tokens/s |
| --- | ---: |
| **Writes code** | **94** |
| **Writes English** | **78** |
| **Writes Korean** | **55** |
| **Reads your prompt** | **2,150** |

<sub>IQ3_XXS with the DFlash-2 drafter, greedy, 256 tokens. Prompt speed: 2,638 tokens, drafter off. [How it got here](docs/speed.md).</sub>

## Models

| Model | File | Size |
| --- | --- | ---: |
| **Meta Muse Glimmer 1.5 30B** | GSQ-RCO IQ3\_XXS | 11.76 GiB |
| **DFlash-2 drafter** (optional, faster) | `dflash-*.gguf` | under 2 GiB |

[Download from Hugging Face](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)

## Install

You need Linux, ROCm (with `hipcc`) and Rust 1.85 or newer.

**1. Build**

```sh
git clone https://github.com/SKY138m/swik
cd swik
cargo build --release
```

**2. Get the model**

```sh
python3 -m venv .venv
.venv/bin/pip install -U huggingface_hub
.venv/bin/hf download ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF \
  --include "*IQ3_XXS.gguf" --include "dflash-*" --local-dir models
```

**3. Ask something**

```sh
./target/release/swik \
  --model models/Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
  --draft models/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf \
  --prompt "Write a snake game in Python."
```

## Hardware

| Graphics card | Status |
| --- | --- |
| **RX 9070** | Tested |
| **RX 9070 XT, other gfx1201 cards** | Should work, not tested yet |
| **RX 9060 XT 16 GB (gfx1200)** | Builds, not tested yet |

Have one of the untested cards? [Tell me how it went](https://github.com/SKY138m/swik/issues).

## Options

| Option | What it does |
| --- | --- |
| `--draft <file>` | Uses the drafter for faster answers |
| `--system <text>` | Adds a system prompt |
| `--device <n>` | Picks the graphics card |
| `--reasoning <level>` | How long it thinks: `low`, `medium`, `high`, `xhigh` (default) |
| `--show-thinking` | Shows the thinking before the answer |

`swik --help` lists the rest.

## Docs

[How a token is made](docs/flow.md) · [Glimmer 1.5 inside](docs/glimmer.md) · [Speed log](docs/speed.md) · [Report a bug](https://github.com/SKY138m/swik/issues)

## Credits

swik builds on work by [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (quantization tables and formats), [Strata](https://github.com/Niko1221/Strata) (drafting and kernel designs) and [DFlash](https://github.com/z-lab/dflash) (the draft method). What came from where is listed in [Third-party notices](THIRD_PARTY.md).

---

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)
