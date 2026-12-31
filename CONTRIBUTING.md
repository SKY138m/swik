# Contributing to swik

## Pull requests

- Open pull requests against `nightly`.
- One feature or fix per pull request. Above 15 files or 600 changed lines, open an issue first.
- Until your first pull request is merged, keep one open at a time.
- Title pull requests and commits `type(module): what changed`, like `fix(warehouse): retry failed SSD reads`.
- AI may write all of it, and you do not have to be able to explain every line. Say that AI wrote it, and show with tests and measurements that swik got better.
- Do not add an option to turn a speedup on. If it is faster, make it the default. If it is not, leave it out.

The **CPU tests** and **Type check** jobs run on every pull request and have to pass.
Pull requests from outside are squashed into one commit.

## Testing

```sh
cargo test --release --no-default-features   # no GPU or ROCm needed
cargo test --release                         # needs ROCm
HIPCC=true AR=true cargo check --all-targets # types of the GPU code, no ROCm needed
```

List what you ran and what came out. Put anything you could not run under **Not run**.

**If you change a kernel,** say which GPU you ran it on and whether the output still matches the old kernel: bit for bit, the same tokens, or how far off.

**If you claim a speedup,** include:

- the GPU, OS, model file and exact command
- before and after, from the same machine with the same settings, for both writing and prompt reading
- the median of at least three runs each, alternating between the two versions
- the full benchmark output, and whether the GPU was rented

Use [benchmarks/](benchmarks/README.md) for Glimmer and `nano_run eval-tokens` for Nano.

## README and docs

- If your change affects how people use swik, update the docs in the same pull request.
- Fixes to wrong or outdated text are welcome. Open an issue before you add a new page or a long section.
- If a page already explains something, link to it instead of repeating it.
- Use plain, direct sentences.

## Code from other projects

Do not copy code from other repositories into a pull request, whatever their license. If swik needs a table or a piece of code from elsewhere, open an issue. The maintainer adds it with its license in [THIRD_PARTY.md](THIRD_PARTY.md). If you build on someone's idea, name the source there too.

Your contribution is under the [MIT license](LICENSE), like the rest of swik.

## Graphics cards

swik takes RDNA 4 code only for now. RDNA 3 is planned for later.

## Issues

- If an issue lacks what is needed to reproduce it, we ask once and close it after 14 days without an answer. It reopens when the details arrive.
- A bug that was reproduced stays open until it is fixed.
- A feature we will not build is closed with the reason. One that may come later gets the `later` label.

## Releases

`nightly` is where development happens, and `main` is the stable version. When `nightly` passes the kernel checks and the speed runs on a real GPU, the maintainer merges it into `main` and tags it.

Tags look like `v0.2.0`. A new model or feature raises the middle number, and a fix raises the last one. Speed numbers in the README come from a tagged version.
