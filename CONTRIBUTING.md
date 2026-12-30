# Contributing to swik

## Pull requests

- Open pull requests against `nightly`.
- Name the branch `feat/`, `fix/`, `perf/`, `docs/` or `release/` plus a few English words, like `fix/ssd-read-retry`.
- One feature or fix per pull request.
- Title pull requests and commits `module : what changed`, like `warehouse : retry failed SSD reads`.
- Say whether AI wrote any of it.

## Testing

```sh
cargo test --release --no-default-features   # no GPU or ROCm needed
cargo test --release                         # needs ROCm
```

List what you ran and what came out. Put anything you could not run under **Not run**.

**If you change a kernel,** say which GPU you ran it on and whether the output still matches the old kernel: bit for bit, the same tokens, or how far off.

**If you claim a speedup,** include:

- the GPU, OS, model file and exact command
- before and after, from the same machine with the same settings, for both writing and prompt reading
- the full benchmark output

Use [benchmarks/](benchmarks/README.md) for Glimmer and `nano_run eval-tokens` for Nano.

## Code from other projects

Do not copy code from other repositories, whatever their license. If you build on someone's idea, name the source in [THIRD_PARTY.md](THIRD_PARTY.md).
