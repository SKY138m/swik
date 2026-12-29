#!/usr/bin/env python3
"""Validate the nano_cpu smoke artifacts.

Checks tokens.json, the SWIKLOG1 logits files (batch 1 vs batch 32), and the
position-5 capture manifest / tensor files.  This checker is specific to the
NemoChonk Nano IQ2_S model used by the README smoke test.
"""

import argparse
import array
import json
import math
import os
import struct
import sys


EXPECTED_PROMPT_TOKENS = [1, 2599, 9056, 1398, 10188, 1460]
EXPECTED_MOE_LAYERS = [
    3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20,
    22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37,
]


def fail(msg):
    print(f"FAIL: {msg}")
    raise SystemExit(1)


def read_swiklog(path):
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 20:
        fail(f"{path}: shorter than SWIKLOG1 header")
    magic = data[:8]
    version, n_tokens, n_vocab = struct.unpack_from("<III", data, 8)
    if magic != b"SWIKLOG1":
        fail(f"{path}: bad magic {magic!r}")
    if version != 1:
        fail(f"{path}: bad version {version}")
    off = 20
    if len(data) < off + 4 * n_tokens:
        fail(f"{path}: truncated token ids")
    token_ids = list(struct.unpack_from(f"<{n_tokens}i", data, off))
    off += 4 * n_tokens
    expected_bytes = off + 4 * n_tokens * n_vocab
    if len(data) != expected_bytes:
        fail(f"{path}: size {len(data)} != expected {expected_bytes}")
    values = array.array("f")
    values.frombytes(data[off:])
    if sys.byteorder != "little":
        values.byteswap()
    return magic, version, n_tokens, n_vocab, token_ids, values


def check_tokens(smoke_dir):
    path = os.path.join(smoke_dir, "tokens.json")
    with open(path) as f:
        meta = json.load(f)
    prompt_tokens = meta["prompt_tokens"]
    answer_tokens = meta["answer_tokens"]
    all_tokens = meta["all_tokens"]
    if prompt_tokens[: len(EXPECTED_PROMPT_TOKENS)] != EXPECTED_PROMPT_TOKENS:
        fail(f"prompt token prefix {prompt_tokens} does not start with {EXPECTED_PROMPT_TOKENS}")
    if len(answer_tokens) != 8:
        fail(f"expected 8 answer tokens, got {len(answer_tokens)}")
    if all_tokens != prompt_tokens + answer_tokens:
        fail("all_tokens != prompt_tokens + answer_tokens")
    if len(all_tokens) != meta["n_total_tokens"]:
        fail("n_total_tokens mismatch")
    if not meta.get("prompt_tokens_validated"):
        fail("prompt_tokens_validated is not true")
    if "n_ctx" not in meta or meta["n_ctx"] <= 0:
        fail("n_ctx missing/invalid")
    if meta.get("n_gpu_layers") != 0 or meta.get("backend") != "cpu":
        fail("tokens.json does not describe a CPU-only run")
    print(f"tokens.json: prompt_tokens={prompt_tokens}")
    print(f"             answer_tokens={answer_tokens}")
    print(f"             n_ctx={meta['n_ctx']} n_batch={meta['n_batch']} "
          f"n_ubatch={meta['n_ubatch']} n_vocab={meta['n_vocab']} "
          f"n_generated={meta['n_generated']} stop_reason={meta['stop_reason']}")
    return meta


def check_logits(smoke_dir, meta):
    b1_path = os.path.join(smoke_dir, "logits_b1.swiklog")
    b32_path = os.path.join(smoke_dir, "logits_b32.swiklog")
    b1 = read_swiklog(b1_path)
    b32 = read_swiklog(b32_path)
    for label, rec in (("logits_b1.swiklog", b1), ("logits_b32.swiklog", b32)):
        _, version, n_tokens, n_vocab, token_ids, values = rec
        if n_tokens != len(meta["all_tokens"]):
            fail(f"{label}: n_tokens {n_tokens} != {len(meta['all_tokens'])}")
        if n_vocab != meta["n_vocab"]:
            fail(f"{label}: n_vocab {n_vocab} != {meta['n_vocab']}")
        if token_ids != meta["all_tokens"]:
            fail(f"{label}: token ids differ from all_tokens")
        if len(values) != n_tokens * n_vocab:
            fail(f"{label}: logits length mismatch")
        print(f"{label}: version={version} n_tokens={n_tokens} "
              f"n_vocab={n_vocab} bytes={20 + 4 * n_tokens + 4 * n_tokens * n_vocab}")
    if b1[4] != b32[4]:
        fail("batch 1 and batch 32 token ids differ")
    if b1[5].typecode != b32[5].typecode or len(b1[5]) != len(b32[5]):
        fail("logits shapes differ")

    max_abs = 0.0
    sum_abs = 0.0
    n = len(b1[5])
    per_token_max = []
    row = b32[3]
    for t in range(b32[2]):
        base = t * row
        tmax = 0.0
        for i in range(row):
            d = abs(b1[5][base + i] - b32[5][base + i])
            if d > tmax:
                tmax = d
            if d > max_abs:
                max_abs = d
            sum_abs += d
        per_token_max.append(tmax)
    mean_abs = sum_abs / n if n else 0.0
    print(f"batch1-vs-batch32 logits: max_abs={max_abs:.9g} mean_abs={mean_abs:.9g}")
    print(f"  per-token max_abs={[round(x, 9) for x in per_token_max]}")
    return max_abs, mean_abs


def parse_dims(text):
    dims = tuple(int(x) for x in text.split(","))
    if len(dims) != 4:
        fail(f"manifest dims do not have 4 entries: {text}")
    return dims


def numel(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def check_capture(capture_dir):
    manifest_path = os.path.join(capture_dir, "manifest.tsv")
    with open(manifest_path) as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]
    entries = {}
    for line in lines:
        fields = line.split("\t")
        if len(fields) != 4:
            fail(f"bad manifest line: {line!r}")
        name, dtype, dims_text, filename = fields
        dims = parse_dims(dims_text)
        path = os.path.join(capture_dir, filename)
        if not os.path.isfile(path):
            fail(f"missing tensor file {filename}")
        size = os.path.getsize(path)
        elem_size = {"f32": 4, "i32": 4}.get(dtype)
        if elem_size is None:
            fail(f"unexpected dtype {dtype} for {name}")
        if size != numel(dims) * elem_size:
            fail(f"{name}: file size {size} != {numel(dims) * elem_size}")
        if name in entries:
            fail(f"duplicate manifest entry {name}")
        entries[name] = (dtype, dims, filename, size)
    if len(entries) != len(lines):
        fail("manifest duplicate rows")

    expected_l_out = {f"l_out-{i}" for i in range(40)}
    actual_l_out = {n for n in entries if n.startswith("l_out-")}
    if actual_l_out != expected_l_out:
        fail(f"l_out set mismatch: missing={sorted(expected_l_out - actual_l_out)} "
             f"extra={sorted(actual_l_out - expected_l_out)}")
    if "result_norm" not in entries:
        fail("result_norm missing from manifest")

    expected_moe = set(EXPECTED_MOE_LAYERS)
    for kind in ("ffn_moe_topk", "ffn_moe_weights", "ffn_moe_up", "ffn_moe_down"):
        prefix = kind + "-"
        actual = {int(n[len(prefix):]) for n in entries if n.startswith(prefix)}
        if actual != expected_moe:
            fail(f"{kind} layer set mismatch: missing={sorted(expected_moe - actual)} "
                 f"extra={sorted(actual - expected_moe)}")

    expected_dims = {
        "l_out-": ("f32", (3, 3072, 1, 1)),
        "ffn_moe_topk-": ("i32", (10, 1, 1, 1)),
        "ffn_moe_weights-": ("f32", (1, 10, 1, 1)),
        "ffn_moe_up-": ("f32", (4096, 10, 1, 1)),
        "ffn_moe_down-": ("f32", (768, 10, 1, 1)),
    }
    for name, (dtype, dims, filename, size) in entries.items():
        if name == "result_norm":
            want = ("f32", (3072, 1, 1, 1))
            if (dtype, dims) != want:
                fail(f"{name}: dtype/dims {(dtype, dims)} != {want}")
            continue
        for prefix, want in expected_dims.items():
            if name.startswith(prefix):
                if (dtype, dims) != want:
                    fail(f"{name}: dtype/dims {(dtype, dims)} != {want}")
                break

    total = 40 + 1 + 28 * 4
    if len(entries) != total:
        fail(f"manifest has {len(entries)} entries, expected {total}")
    total_bytes = sum(e[3] for e in entries.values())

    # Content sanity: expert ids are valid and distinct, activations are finite.
    for layer in EXPECTED_MOE_LAYERS:
        path = os.path.join(capture_dir, f"ffn_moe_topk-{layer}.bin")
        with open(path, "rb") as f:
            ids = struct.unpack("<10i", f.read())
        if any(x < 0 or x >= 512 for x in ids) or len(set(ids)) != 10:
            fail(f"ffn_moe_topk-{layer}: invalid expert ids {ids}")
        path = os.path.join(capture_dir, f"ffn_moe_weights-{layer}.bin")
        with open(path, "rb") as f:
            weights = struct.unpack("<10f", f.read())
        if not all(math.isfinite(x) for x in weights):
            fail(f"ffn_moe_weights-{layer}: non-finite weight")
    for name in ("l_out-0", "result_norm", "ffn_moe_up-3", "ffn_moe_down-3"):
        path = os.path.join(capture_dir, name + ".bin")
        with open(path, "rb") as f:
            raw = f.read()
        vals = array.array("f")
        vals.frombytes(raw)
        if sys.byteorder != "little":
            vals.byteswap()
        if not all(math.isfinite(x) for x in vals):
            fail(f"{name}: non-finite value")
        if max(abs(x) for x in vals) == 0.0:
            fail(f"{name}: all zeros")
    print(f"capture: {len(entries)} tensors, {total_bytes} raw bytes, "
          f"l_out=40, result_norm=1, moe_layers=28")
    with open(os.path.join(capture_dir, "ffn_moe_topk-3.bin"), "rb") as f:
        print(f"  ffn_moe_topk-3 ids={list(struct.unpack('<10i', f.read()))}")
    for sample in ("l_out-0", "result_norm", "ffn_moe_topk-3",
                   "ffn_moe_weights-3", "ffn_moe_up-3", "ffn_moe_down-3"):
        dtype, dims, filename, size = entries[sample]
        print(f"  {sample}: dtype={dtype} dims={','.join(map(str, dims))} "
              f"file={filename} bytes={size}")
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-dir", default=os.path.join(os.path.dirname(__file__), "smoke"))
    ap.add_argument("--capture-dir", default=None)
    args = ap.parse_args()
    capture_dir = args.capture_dir or os.path.join(args.smoke_dir, "capture_p5")
    meta = check_tokens(args.smoke_dir)
    check_logits(args.smoke_dir, meta)
    check_capture(capture_dir)
    print("SMOKE CHECK PASSED")


if __name__ == "__main__":
    main()
