This is the development branch. For the stable version, use main.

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
  <img src="https://img.shields.io/badge/OS-Linux%20%7C%20Windows-FCC624" alt="Linux and Windows">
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

<sub>IQ3_XXS with the DFlash-2 drafter, greedy, 256 tokens. Prompt speed: 2,638 tokens, drafter off. [Performance notes](docs/speed.md).</sub>

## Models

| Model | File | Size |
| --- | --- | ---: |
| **Meta Muse Glimmer 1.5 30B** | GSQ-RCO IQ3\_XXS | 11.76 GiB |
| **DFlash-2 drafter** (optional, faster) | `dflash-*.gguf` | under 2 GiB |

[Download from Hugging Face](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)

## Install

On Linux you need ROCm (with `hipcc`) and Rust 1.89 or newer. Windows 11 x64
uses the AMD HIP SDK; see [Windows](docs/windows.md) for the current status and
the full build notes.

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

### Windows (HIP SDK, experimental)

You need Windows 11 x64, the AMD HIP SDK 7.2 or newer (RDNA4 `gfx1200`/
`gfx1201`), the Rust MSVC toolchain, and Visual Studio Build Tools. See the
[HIP SDK for Windows](https://rocm.docs.amd.com/projects/install-on-windows/en/docs-7.2/index.html)
installation guide.

```powershell
$env:HIP_PATH = "C:\Program Files\AMD\ROCm\7.2"
$env:PATH = "$env:HIP_PATH\bin;$env:PATH"
cargo build --release
```

Make sure the default Rust target is the MSVC toolchain
(`x86_64-pc-windows-msvc`).

Copy the HIP SDK's `amdhip64_*.dll` next to `target\release\swik.exe` (or put
its directory on `PATH`), then run:

```powershell
.\target\release\swik.exe `
  --model models\Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf `
  --draft models\dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf `
  --prompt "Write a snake game in Python."
```

Windows support is implemented in this tree. See [docs/windows.md](docs/windows.md)
for the current status, known limits, and verification checklist.

## Hardware

swik runs on RDNA 4 cards only for now. RDNA 3 is planned for later.

| Graphics card | Status |
| --- | --- |
| **RX 9070** | Works (used for development) |
| **RX 9070 XT, other gfx1201 cards** | Works |
| **RX 9060 XT 16 GB (gfx1200)** | Builds, not run yet |

Using a card other than the RX 9070? [Tell me how it went](https://github.com/SKY138m/swik/issues).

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

[How a token is made](docs/flow.md) · [Glimmer 1.5 inside](docs/glimmer.md) · [Performance notes](docs/speed.md) · [Experiments](docs/experiments.md) · [Windows](docs/windows.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Report a bug](https://github.com/SKY138m/swik/issues)

## Credits

swik builds on work by [llama.cpp / ggml](https://github.com/ggml-org/llama.cpp) (quantization tables and formats), [Strata](https://github.com/Niko1221/Strata) (drafting and kernel designs) and [DFlash](https://github.com/z-lab/dflash) (the draft method). What came from where is listed in [Third-party notices](THIRD_PARTY.md).

---

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)
