#!/usr/bin/env python3
"""Measure verify-path quality against an F32 reference.

For each prompt, the reference process prefills the prompt in F32, generates
16 greedy continuation tokens in F32, and records F32 m=16 verify logits for
that continuation. It also saves the prompt-only KV cache. Every mode loads
that same F32 prompt KV cache, verifies the same 16 tokens, and is compared
against the F32 logits (KL and top-1 agreement, after the model's logit scale
and softcap). This holds the prompt context and teacher-forced tokens fixed and
isolates the verify path.

Usage:
  python3 benchmarks/quality_eval.py --modes iu8,qkvg,fp16,q8_1
  python3 benchmarks/quality_eval.py --modes iu8,qkvg --limit-per-lang 4
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("SWIK_MODEL", "")
BIN = os.path.join(
    ROOT, "target", "release", "verify_eval" + (".exe" if os.name == "nt" else "")
)
SUITE = os.path.join(ROOT, "benchmarks", "prompts.json")
TOKENS = os.path.join(ROOT, "benchmarks", "tokens")
STEPS = 16


def load_logits(path, steps):
    data = np.fromfile(path, dtype=np.float32)
    if data.size % steps != 0:
        raise ValueError(f"{path}: {data.size} floats not divisible by {steps}")
    return data.reshape(steps, -1)


def distribution_metrics(ref, mode):
    """Return per-position KL(ref || mode) and top-1 agreement fraction."""
    ref = ref.astype(np.float64, copy=False)
    mode = mode.astype(np.float64, copy=False)
    if ref.shape != mode.shape:
        raise ValueError(f"shape mismatch: ref={ref.shape} mode={mode.shape}")
    ref_max = ref.max(axis=1, keepdims=True)
    mode_max = mode.max(axis=1, keepdims=True)
    ref_lse = np.log(np.exp(ref - ref_max).sum(axis=1, keepdims=True)) + ref_max
    mode_lse = np.log(np.exp(mode - mode_max).sum(axis=1, keepdims=True)) + mode_max
    log_p = ref - ref_lse
    log_q = mode - mode_lse
    kl = np.maximum(np.sum(np.exp(log_p) * (log_p - log_q), axis=1), 0.0)
    top1 = np.argmax(ref, axis=1) == np.argmax(mode, axis=1)
    return kl, top1


def run(cmd, desc):
    t0 = time.time()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        print(f"FAILED {desc} rc={res.returncode}", file=sys.stderr)
        print(res.stderr[-4000:], file=sys.stderr)
        raise SystemExit(res.returncode)
    return res, time.time() - t0


def parse_modes(text):
    modes = [m.strip() for m in text.split(",") if m.strip()]
    allowed = {"iu8", "qkvg", "fp16", "q8_1", "f32"}
    bad = [m for m in modes if m not in allowed]
    if bad:
        raise SystemExit(f"unknown modes: {bad}; allowed: {sorted(allowed)}")
    return modes


def mean_sd(xs):
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--modes", default="iu8,qkvg,fp16,q8_1")
    ap.add_argument("--langs", default="ko,en,code")
    ap.add_argument("--limit-per-lang", type=int, default=0,
                    help="0 means all prompts in the selected languages")
    ap.add_argument("--prompt-ids", default="", help="comma-separated explicit IDs")
    ap.add_argument("--out", default="", help="JSON output path")
    ap.add_argument("--workdir", default="", help="keep temporary files here")
    ap.add_argument("--keep", action="store_true", help="keep per-prompt KV/logits/tokens")
    ap.add_argument("--json-every", type=int, default=0,
                    help="write incremental JSON after every N prompts")
    args = ap.parse_args()
    if not args.model:
        ap.error("set SWIK_MODEL or pass --model")

    modes = parse_modes(args.modes)
    suite = json.load(open(SUITE))
    langs = set(x.strip() for x in args.langs.split(",") if x.strip())
    wanted_ids = set(x.strip() for x in args.prompt_ids.split(",") if x.strip())
    prompts = []
    counts = {lang: 0 for lang in langs}
    for p in suite["prompts"]:
        if p["lang"] not in langs:
            continue
        if wanted_ids and p["id"] not in wanted_ids:
            continue
        if args.limit_per_lang and counts[p["lang"]] >= args.limit_per_lang:
            continue
        counts[p["lang"]] += 1
        prompts.append(p)
    if not prompts:
        raise SystemExit("no prompts selected")

    if not os.path.exists(BIN):
        raise SystemExit(f"missing {BIN}; build with cargo build --release --bin verify_eval")

    workdir = args.workdir or tempfile.mkdtemp(prefix="swik_quality_")
    os.makedirs(workdir, exist_ok=True)
    print(f"prompts={len(prompts)} modes={modes} workdir={workdir}", flush=True)

    # Results indexed by mode -> list of prompt records.
    per_mode = {m: [] for m in modes}
    started = time.time()

    for pi, p in enumerate(prompts, 1):
        pid = p["id"]
        prompt_file = os.path.join(TOKENS, f"{pid}.txt")
        if not os.path.exists(prompt_file):
            raise SystemExit(f"missing token file {prompt_file}; run the tokenization step first")
        base = os.path.join(workdir, pid)
        ref_tokens = base + ".tokens"
        ref_logits = base + ".ref.f32"
        ref_kv = base + ".kv"
        _, t_ref = run(
            [
                BIN, "ref", "--model", args.model, "--prompt", prompt_file,
                "--steps", str(STEPS), "--out-tokens", ref_tokens,
                "--out-logits", ref_logits, "--out-kv", ref_kv,
            ],
            f"ref {pid}",
        )
        ref = load_logits(ref_logits, STEPS)
        recs = []
        for mode in modes:
            mode_logits = base + f".{mode}.f32"
            _, t_eval = run(
                [
                    BIN, "eval", "--model", args.model, "--mode", mode,
                    "--kv", ref_kv, "--batch", ref_tokens,
                    "--out-logits", mode_logits,
                ],
                f"eval {pid} {mode}",
            )
            mode_arr = load_logits(mode_logits, STEPS)
            kl, top1 = distribution_metrics(ref, mode_arr)
            rec = {
                "id": pid,
                "lang": p["lang"],
                "mode": mode,
                "kl_mean": float(kl.mean()),
                "kl_max": float(kl.max()),
                "top1": float(top1.mean()),
                "ref_time_s": t_ref,
                "eval_time_s": t_eval,
            }
            per_mode[mode].append(rec)
            recs.append(rec)
            if not args.keep:
                os.remove(mode_logits)

        print(
            f"[{pi:2d}/{len(prompts)}] {pid} {p['lang']:4s} ref={t_ref:.1f}s "
            + " ".join(
                f"{r['mode']}:KL={r['kl_mean']:.6f}/top1={r['top1']*100:.1f}%"
                for r in recs
            ),
            flush=True,
        )
        if not args.keep:
            os.remove(ref_logits)
            os.remove(ref_kv)
            os.remove(ref_tokens)
        if args.json_every and pi % args.json_every == 0:
            write_json(args.out, per_mode, started, prompts)

    write_json(args.out, per_mode, started, prompts)
    print("\n=== Aggregate ===")
    for mode in modes:
        recs = per_mode[mode]
        kl = [r["kl_mean"] for r in recs]
        top = [r["top1"] for r in recs]
        kl_mean, kl_sd = mean_sd(kl)
        top_mean, top_sd = mean_sd(top)
        print(
            f"{mode:5s} prompts={len(recs):2d} KL={kl_mean:.6f}±{kl_sd:.6f} "
            f"top1={top_mean*100:.2f}%±{top_sd*100:.2f}%"
        )
        for lang in sorted(langs):
            sub = [r for r in recs if r["lang"] == lang]
            if not sub:
                continue
            k, ks = mean_sd([r["kl_mean"] for r in sub])
            t, ts = mean_sd([r["top1"] for r in sub])
            print(
                f"      {lang:4s} n={len(sub):2d} KL={k:.6f}±{ks:.6f} "
                f"top1={t*100:.2f}%±{ts*100:.2f}%"
            )
    if args.workdir and not args.keep:
        print(f"workdir {workdir} still exists; remove it if you no longer need the logs")


def write_json(path, per_mode, started, prompts):
    if not path:
        return
    summary = {}
    for mode, recs in per_mode.items():
        if not recs:
            continue
        kl = [r["kl_mean"] for r in recs]
        top = [r["top1"] for r in recs]
        summary[mode] = {
            "n_prompts": len(recs),
            "kl_mean": float(np.mean(kl)),
            "kl_sd": float(np.std(kl, ddof=1)) if len(kl) > 1 else 0.0,
            "top1_mean": float(np.mean(top)),
            "top1_sd": float(np.std(top, ddof=1)) if len(top) > 1 else 0.0,
            "prompts": recs,
        }
    payload = {
        "model": args.model,
        "steps": STEPS,
        "prompt_count": len(prompts),
        "elapsed_s": time.time() - started,
        "modes": summary,
    }
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=1)


if __name__ == "__main__":
    main()
