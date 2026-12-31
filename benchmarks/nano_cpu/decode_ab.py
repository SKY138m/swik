#!/usr/bin/env python3
"""Alternating A/B decode timing for the Nano eval-tokens replay.

Usage:
  decode_ab.py --model MODEL --tokens TOKENS.json \
      --bin-a OLD/nano_run --bin-b NEW/nano_run [--pairs 5] [--slots 5767]
      [--ctx 256] [--ref-sha HEX] [--extra ARG ...]

Both binaries run eval-tokens on the same token list with --warmup and
--no-warm-start, alternating A,B,A,B so warm-up and drift affect both sides
equally.  Each run's logits are hashed and deleted; when --ref-sha is given a
different hash is counted as an error.  The output prints the median and range
of each side, the median of the paired differences (B - A), the error count and
the number of timed tokens.
"""
import argparse
import hashlib
import os
import re
import statistics
import subprocess
import sys
import tempfile

TIMING = re.compile(r"in ([0-9.]+)s \(([0-9]+) tokens\)")


def run_one(binary, args, extra, ref_sha):
    fd, logits = tempfile.mkstemp(prefix="nano_ab_", suffix=".swiklog")
    os.close(fd)
    cmd = [
        binary, "eval-tokens",
        "--model", args.model, "--tokens", args.tokens, "--logits-out", logits,
        "--expert-slots", str(args.slots), "--ctx", str(args.ctx),
        "--warmup", "--no-warm-start", *extra,
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            return None, None, f"exit {proc.returncode}: {proc.stderr[-300:]}"
        match = TIMING.search(proc.stdout)
        if not match:
            return None, None, f"no timing line: {proc.stdout[-300:]}"
        tokens = int(match.group(2))
        ms = float(match.group(1)) * 1000.0 / tokens
        if ref_sha:
            with open(logits, "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()
            if sha != ref_sha:
                return ms, tokens, f"logits {sha[:12]} != ref {ref_sha[:12]}"
        return ms, tokens, None
    finally:
        try:
            os.unlink(logits)
        except OSError:
            pass


def median(values):
    return statistics.median(values) if values else float("nan")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--bin-a", required=True)
    parser.add_argument("--bin-b", required=True)
    parser.add_argument("--pairs", type=int, default=5)
    parser.add_argument("--slots", type=int, default=5767)
    parser.add_argument("--ctx", type=int, default=256)
    parser.add_argument("--ref-sha", default="")
    parser.add_argument("--extra", nargs=argparse.REMAINDER, default=[])
    args = parser.parse_args()
    extra = args.extra[1:] if args.extra[:1] == ["--"] else args.extra

    a_ms, b_ms, errors, work = [], [], 0, 0
    for index in range(args.pairs):
        order = (("A", args.bin_a, a_ms), ("B", args.bin_b, b_ms))
        if index % 2:
            order = (order[1], order[0])
        for side, binary, store in order:
            ms, tokens, error = run_one(binary, args, extra, args.ref_sha)
            if error:
                errors += 1
                print(f"[pair {index} {side}] {error}", file=sys.stderr)
            else:
                store.append(ms)
                work += tokens
    if not a_ms or not b_ms:
        print(f"AB pairs={args.pairs} errors={errors} work_tokens={work} INVALID")
        return 1
    paired = [b - a for a, b in zip(a_ms, b_ms)]
    print(
        f"AB pairs={min(len(a_ms), len(b_ms))}/{args.pairs} errors={errors} "
        f"work_tokens={work} "
        f"A_median={median(a_ms):.3f} A_range=[{min(a_ms):.3f},{max(a_ms):.3f}] "
        f"B_median={median(b_ms):.3f} B_range=[{min(b_ms):.3f},{max(b_ms):.3f}] "
        f"delta_median={median(paired):+.3f} "
        f"delta_range=[{min(paired):+.3f},{max(paired):+.3f}]"
    )
    return 0 if errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
