# AGENTS.md

- Follow [CONTRIBUTING.md](CONTRIBUTING.md) and fill in [the pull request template](.github/pull_request_template.md).
- Do not merge pull requests or push to `main` or `nightly`.
- Do not run `cargo fmt`.
- Change `hip/kernels.h` and `src/gpu/ffi.rs` together. The compiler does not catch a mismatch.
- Before you push, run `cargo test --release --no-default-features` and `HIPCC=true AR=true cargo check --all-targets`. The same two run on every pull request.
- `--no-default-features` skips every kernel. To test a kernel, run its check in `src/bin/` on a real GPU.
- Before optimizing, look in [docs/experiments.md](docs/experiments.md) and [benchmarks/nano_cpu/README.md](benchmarks/nano_cpu/README.md) for what was already tried.
- Label speed numbers that did not come from a real run as estimates.
- When you change `README.md`, make the same change in `README.ko.md`.
