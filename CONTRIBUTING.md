# Contributing to swik

Bug reports, results from untested cards, and pull requests are welcome.
Using a coding agent? It should also read [AGENTS.md](AGENTS.md).

## Pull requests

- Branch from `nightly` and open the pull request against `nightly`. `main` holds the stable version only.
- Name the branch `feat/`, `fix/`, `perf/`, `docs/` or `release/` plus a few English words, like `fix/ssd-read-retry`.
- One feature or fix per pull request.
- Title pull requests and commits `module : what changed`, like `warehouse : retry failed SSD reads`. The module is the file or area you changed: `server`, `nano-mtp`, `hip`, `docs`.
- Say whether AI wrote any of it. You answer for every line either way.

## Testing

The [README](README.md#install) covers the build. These are the tests:

```sh
cargo test --release --no-default-features   # no GPU or ROCm needed
cargo test --release                         # needs ROCm
```

List what you ran and what came out. Put anything you could not run, such as GPU checks without a Radeon, under **Not run**.

**If you change a kernel,** also say which GPU you ran it on and whether the output still matches the old kernel: bit for bit, the same tokens, or how far off.

**If you claim a speedup,** also include:

- the GPU, OS, model file and exact command
- before and after, from the same machine with the same settings, for both writing and prompt reading
- the full benchmark output, not only the best number

[benchmarks/](benchmarks/README.md) has the tools for Glimmer. For Nano, use `nano_run eval-tokens`.

## Code from other projects

Write your own code. Do not copy it from other repositories, whatever their license. Ideas, papers and file formats are fine to build on: name the source in [THIRD_PARTY.md](THIRD_PARTY.md), which also lists the few ported parts already here.
