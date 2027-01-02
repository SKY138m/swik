# Copying experts before the router asks

A missed expert is copied from RAM after the router has picked it. The table of
`src/expert_ahead.rs`, which now reads experts from the SSD early, could name
the experts when the token is known, before layer 0. `predict_hits.py` asks from
expert records whether that is worth building.

## Design of the prefetch (not built)

When the next token is known, look up `(previous token, token)`, then the token
alone. For each layer in order, copy the named experts that are not in VRAM into
scratch on a copy stream of their own. The router still decides: the layer uses
a scratch copy it asked for, copies what is missing as today, and ignores the
rest. A guess never changes which experts are used, counted or kept, so the
answer does not change.

| Where a guess goes | Cost of a wrong guess | |
| --- | --- | --- |
| Scratch of the pass | Bus time and scratch room | Chosen |
| A VRAM slot, early | Also evicts an expert that may be needed | No |
| Pinned RAM only | Saves no bus time | No |

A trained expert head in place of the table needs the same copy path.

Open: the scratch of a layer is sized for the misses of one token, and wrong
guesses need more.

## Measure

Record conversations (see [README.md](README.md)), then:

```sh
python3 benchmarks/expert_usage/predict_hits.py benchmarks/expert_usage/records/*.bin \
  --step-ms STEP --pcie-gbs BUS
```

`STEP` is the time of one decoded token from `nano_run generate`, and `BUS` the
`PCIe pinned RAM : L` number of `swik probe`. Records made before
`prompt_token_ids` was added to the metadata still work, but the table starts
empty, so they guess less than the engine would.

| Output | Meaning |
| --- | --- |
| `missing experts guessed` | Share of the experts not in VRAM that the table named |
| `copies that were used` | Share of the copies that the router then asked for |
| `wasted` | MB per token copied for nothing |
| `in time` | Share of the missing experts that were named and arrived before their layer |
| `all copies done` | Share of tokens where everything queued up to that layer had arrived |

## What the numbers rest on

- VRAM is simulated: the `score` replacement, 24 moves per token, and a refill
  after the prompt. Compare `simulated VRAM hit rate` with `--hit-timeline` of
  the engine before trusting the rest.
- The records come from llama.cpp, one token at a time. Drafting, which checks
  several tokens at once, is not modelled.
- Layer times are equal, and a layer needs its experts halfway through its time
  (`--need-at`).
- The copy queue is empty when a token starts. Today's copies of the misses
  that were not guessed share the bus and are not counted, so `in time` is an
  upper figure.

Tests: `python3 benchmarks/expert_usage/test_predict_hits.py`.
