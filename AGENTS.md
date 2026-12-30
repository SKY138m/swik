# AGENTS.md

swik is an LLM inference engine for RDNA 4: Rust in `src/`, HIP kernels in `hip/`. Pull request, testing and code-origin rules are in [CONTRIBUTING.md](CONTRIBUTING.md).

- **No GPU or ROCm:** build and test with `--no-default-features`. This skips every HIP kernel and GPU binary, so passing says nothing about them. `swik serve --fake` runs the server without a model.
- **Kernel signatures live in three places:** `hip/kernels.h`, the matching declaration in `src/gpu/ffi.rs`, and the safe wrapper in `src/gpu/mod.rs`. Change them together. A new `.hip` file also goes in the `sources` list in `build.rs`.
- **Kernel checks:** `src/bin/*_check.rs`, `test_il.rs` and `test_quant13.rs` compare kernels with a reference on a real GPU. The comment at the top of each says what it needs.
- **GPU-only binaries** need a `[[bin]]` entry with `required-features = ["hip"]` in `Cargo.toml`.
- **Do not run `cargo fmt`.** The code is not rustfmt-formatted, and it would rewrite most files.
- **Before optimizing,** look in [docs/experiments.md](docs/experiments.md) (Glimmer) and [benchmarks/nano_cpu/README.md](benchmarks/nano_cpu/README.md) (Nano). Many ideas were already tried and were slower.
- **Speed numbers come from a real run.** Label anything counted from assembly, emulated or calculated as an estimate.
