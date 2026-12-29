#!/usr/bin/env python3
"""Read the binary expert-usage records written by expert_record.

Binary layout (little endian):

    char     magic[8]              "SWIKEXP1"
    uint32   version               1
    uint32   n_layers              28
    uint32   n_experts             512
    uint32   n_used                10
    uint32   n_prompt_tokens
    uint32   n_generated_tokens
    uint32   n_total_tokens
    int32    layer_ids[n_layers]   actual block indices, ascending
    uint16   experts[n_total_tokens][n_layers][n_used]

The expert ids are stored token-major: token 0 for every layer, then token 1,
and so on.  `prompt_token_range` and `answer_token_range` in the metadata JSON
split the first `n_prompt_tokens` entries from the generated ones.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

HEADER = struct.Struct("<8s7I")


def read_record(path: str | Path) -> dict:
    path = Path(path)
    raw = path.read_bytes()
    if len(raw) < HEADER.size:
        raise ValueError(f"{path}: file is too short")
    magic, version, n_layers, n_experts, n_used, n_prompt, n_gen, n_total = HEADER.unpack_from(raw, 0)
    if magic != b"SWIKEXP1":
        raise ValueError(f"{path}: bad magic {magic!r}")
    if version != 1:
        raise ValueError(f"{path}: unsupported version {version}")
    if n_prompt + n_gen != n_total:
        raise ValueError(f"{path}: token count mismatch")
    off = HEADER.size
    layer_ids = list(struct.unpack_from(f"<{n_layers}i", raw, off))
    off += 4 * n_layers
    n_values = n_total * n_layers * n_used
    expected = off + 2 * n_values
    if len(raw) != expected:
        raise ValueError(f"{path}: expected {expected} bytes, got {len(raw)}")
    experts = np.frombuffer(raw, dtype="<u2", count=n_values, offset=off)
    experts = experts.reshape(n_total, n_layers, n_used)
    if experts.size and int(experts.max()) >= n_experts:
        raise ValueError(f"{path}: expert id out of range")
    flat = experts.reshape(-1, n_used)
    ordered = np.sort(flat, axis=1)
    if ordered.shape[1] > 1 and np.any(ordered[:, 1:] == ordered[:, :-1]):
        raise ValueError(f"{path}: duplicate expert id within a token/layer")
    return {
        "path": str(path),
        "version": version,
        "n_layers": n_layers,
        "n_experts": n_experts,
        "n_used": n_used,
        "n_prompt_tokens": n_prompt,
        "n_generated_tokens": n_gen,
        "n_total_tokens": n_total,
        "layer_ids": layer_ids,
        "experts": experts,
    }


def load_meta(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def count_experts(records: list[dict], n_layers: int, n_experts: int) -> np.ndarray:
    """Sum expert occurrences over records (prompt tokens included)."""
    counts = np.zeros((n_layers, n_experts), dtype=np.int64)
    for rec in records:
        if rec["n_layers"] != n_layers or rec["n_experts"] != n_experts:
            raise ValueError(f"{rec['path']}: unexpected shape")
        experts = rec["experts"]
        for layer in range(n_layers):
            np.add.at(counts[layer], experts[:, layer, :].reshape(-1), 1)
    return counts


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("record")
    ap.add_argument("--meta", default="")
    args = ap.parse_args()
    rec = read_record(args.record)
    print(
        f"layers={rec['n_layers']} experts={rec['n_experts']} used={rec['n_used']} "
        f"prompt={rec['n_prompt_tokens']} generated={rec['n_generated_tokens']} "
        f"total={rec['n_total_tokens']} layer_ids={rec['layer_ids']}"
    )
    if args.meta:
        m = load_meta(args.meta)
        for key in ("thinking_tokens", "final_tokens", "thinking_closed", "stop_reason"):
            print(f"{key}={m.get(key)}")
