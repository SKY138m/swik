# Nano prompt cache

`swik serve` for Mistral 5 Nano can keep the processed prompt state between
requests.  The state consists of the GDP layers' recurrent state, the sparse
attention KV rows, and the token list that produced them.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `--prompt-cache` / `--no-prompt-cache` | on | Keep prompt state between requests. |
| `--prompt-cache-checkpoints N` | 4 | Maximum GDP checkpoints per conversation. |
| `--prompt-cache-interval N` | 16384 | Tokens between GDP checkpoints. |
| `--prompt-cache-ram-gib G` | 2 | RAM limit for saved conversations and checkpoints. |
| `--prompt-state-dir DIR` | off | Save RAM-evicted conversations under `DIR`. |
| `--prompt-state-disk-gib G` | 8 | Size limit for cache files in `DIR`. |

The prompt cache reserves its RAM limit from the expert RAM budget, including
when `--ram-experts-gib` is given explicitly.

## Behavior

- A checkpoint stores only the GDP state plus its position.  Checkpoints are
  written every `--prompt-cache-interval` tokens, at the system-prompt boundary,
  and at N-1 for a prompt of N tokens.  The checkpoint count is capped; the
  system-prompt checkpoint is kept when older checkpoints are dropped.
- A matching prefix is resumed from the nearest earlier checkpoint.  The sparse
  KV cache is truncated to that position and the new tokens are read from there.
  The last prompt token is always processed again so its logits are fresh.
- A request that continues the active conversation reuses its live state.  A
  different conversation or a branch spills the active state to RAM first, then
  rewinds (or restores another conversation).  Saved conversations are evicted
  oldest-first when the RAM limit is exceeded.
- When a saved conversation does not fit in RAM and `--prompt-state-dir` is set,
  it is written to disk.  Files carry a version, model fingerprint, KV format,
  layout hash, full token list, and checksum.  A file that does not match is not
  used; a file with a corrupt payload is deleted and the request starts from
  scratch.  The directory is created with mode 0700 and files with mode 0600.
  The disk limit counts all `state-*.swik` and `state-*.tmp` files in the
  directory, including incompatible or incomplete ones.
- Cancelling or failing a request discards the active cache state and any saved
  copy of the same conversation.  The next request starts from scratch.
- MTP and DFlash drafting disable the prompt cache because the drafter state is
  not cached.  The server logs the reason and uses the ordinary request path.
- Active and RAM-resident conversations are not written to disk on shutdown.
  Only conversations evicted from RAM reach the disk tier.

## Measurements

8K-token tests (`interval=2048`, `prefill_chunk=2048`, 4 decode rows; also
checked with the defaults `interval=16384`, `prefill_chunk=8192`):

| Case | Tokens reused | Mean KL cached \|\| ref | Mean KL ref \|\| cached |
| --- | ---: | ---: | ---: |
| Same prompt (last token recomputed) | 8191 | 0.001683 | 0.001853 |
| Continuation | 8192 | 0.000764 | 0.000757 |
| Mid-prompt branch | 4096 | 0.000036 | 0.000037 |

A-B-A restored 8192 tokens from RAM with KL 0.000764 / 0.000757.  The SSD
restart test restored 8192 tokens with the same KL; an actual `swik serve`
A-B-restart-A run restored 10188 tokens from SSD.  A KV-format mismatch was
ignored.

One 262K measurement (261000 prompt tokens, `ctx=262144`, `interval=16384`,
`prefill_chunk=4096`, `expert_slots=4950`):

| Case | Prompt time | First token |
| --- | ---: | ---: |
| Cold prompt | 326.96 s | 327.90 s |
| Same prompt again | 0.06 s | 0.07 s |
| Continuation to 261008 tokens | 0.09 s | 0.12 s |

The first 262K attempt with `prefill_chunk=8192` failed during the cold prefill
with a HIP out-of-memory error on this PC; the 4096-token chunk completed.  No
baseline comparison was made for that OOM.
