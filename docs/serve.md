# Serving Glimmer (`swik serve`)

An OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`, `/health`)
with streaming, tool calls and the reasoning kept apart in `reasoning_content`.

```bash
swik serve --model Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_XXS.gguf \
           --draft dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf
```

It listens on `127.0.0.1:8080`.

## Defaults

| Setting | Default | Change with |
| --- | --- | --- |
| Temperature | 0 (drafting only works on greedy requests) | `--temperature`, or per request |
| Reasoning | `xhigh` | `--reasoning-effort`, or `reasoning_effort` per request |
| Context | as much as the free VRAM holds | `--ctx` |
| Global-layer KV | Q4 | `--kv q8` |
| Prefill chunk | 512 (256 with Q8) | `--prefill-chunk` |

## KV cache and context length

The 39 sliding-window layers keep only a ring over their window. The 13 global
layers keep every position, as Q4 or Q8 with one FP16 scale per 32 values.

Measured on an RX 9070 (16 GB) with `--draft`, with the desktop running:

| `--kv` | Context that fits |
| --- | --- |
| `q4` | about 470,000 to 520,000 tokens |
| `q8` | about 280,000 tokens |

The exact number depends on the VRAM free at load time and is printed then
(`ctx=...`). Q8 has little margin above 262,144: other programs using VRAM can
push it below.

Compared with full F32 KV on a 13,689-token prompt, the KL divergence of the
next-token distribution was 1.2e-6 with Q4 and 1.7e-6 with Q8.

A long prompt takes a while: a 314,381-token prompt was read in 569 s
(553 tok/s), and decoding with drafting then ran at 9 to 15 tok/s.

## Several turns

One conversation's KV cache is kept. A request whose prompt starts like the
cached one only reads the rest. At the end of each prompt the rings are copied to
host memory, so a client may drop the last reply's reasoning without losing the
cache.

A request from another conversation (for example a title request) takes the
cache over; the next turn of the first one reads its prompt again.

## Log

Each request ends with one line:

```
[swik serve] chatcmpl-swik-2 | prompt 1387 tok (797 cached, 590 new) 0.67s 885.8 tok/s | gen 286 tok 2.71s 105.61 tok/s | draft 217/1050 accepted | stop
```

## OpenCode

Not tested with OpenCode itself; the server was tested with raw OpenAI-style
requests. A provider entry for `opencode.json`:

```json
{
  "provider": {
    "swik": {
      "npm": "@ai-sdk/openai-compatible",
      "options": { "baseURL": "http://127.0.0.1:8080/v1" },
      "models": {
        "Muse-Glimmer-1.5-30B": {
          "name": "Glimmer 1.5 (swik)",
          "limit": { "context": 262144, "output": 32000 },
          "interleaved": { "field": "reasoning_content" }
        }
      }
    }
  }
}
```

## Limits

- Text only.
- One request at a time, one cached conversation.
- `--draft` and `--suffix` have no effect on sampled requests (temperature above 0).
- The default (IU8) prefill gives slightly different logits depending on where a
  prompt was split into chunks, so a reply after a cache hit can differ in wording
  from the same prompt read from the start. `SWIK_PREFILL_FP16=1` avoids this.
