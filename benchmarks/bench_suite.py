#!/usr/bin/env python3
"""Average decode speed and tokens/round over the multi-prompt suite.

Each prompt is run greedily for exactly `--max-tokens` generated tokens (early
EOS stopping is off unless `--stop-eos` is passed), with the DFlash-2 drafter.
Runs use the official model + drafter and report decode tok/s and mtp
(tokens per speculative round).

Modes:
  iu8   default IL/Tile16 IU8 verify
  qkvg  same IU8 path with the fused QKVG branch forced on
  fp16  SWIK_VERIFY_FP16=1
  q8_1  SWIK_VERIFY_Q8_1=1
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = os.environ.get("SWIK_MODEL", "")
DRAFT = os.environ.get("SWIK_DRAFT", "")
BIN = os.path.join(
    ROOT, "target", "release", "glimmer_run" + (".exe" if os.name == "nt" else "")
)
SUITE = os.path.join(ROOT, "benchmarks", "prompts.json")
TOKENS = os.path.join(ROOT, "benchmarks", "tokens")

DECODE_RE = re.compile(
    r"\[glimmer decode\]\s+(\d+) tokens in ([\d.]+)s \(([\d.]+) tok/s\) "
    r"\[spec: rounds=(\d+), suffix=(\d+), acc=(\d+)/(\d+), mtp=([\d.]+)\]"
)
PROF_RE = re.compile(
    r"\[spec prof\] avg/round: propose=([\d.]+)ms verify=([\d.]+)ms "
    r"ingest=([\d.]+)ms total=([\d.]+)ms"
)

MODE_ENV = {
    "iu8": {"SWIK_VERIFY_QKVG": "0"},
    "qkvg": {"SWIK_VERIFY_QKVG": "1"},
    "fp16": {"SWIK_VERIFY_FP16": "1"},
    "q8_1": {"SWIK_VERIFY_Q8_1": "1"},
}
CLEAR_ENV = [
    "SWIK_VERIFY_QKVG",
    "SWIK_VERIFY_FP16",
    "SWIK_VERIFY_Q8_1",
    "SWIK_VERIFY_F32",
    "SWIK_VERIFY_IL",
    "SWIK_TEACHER_FORCE",
    "SWIK_PREFILL_FP16",
    "SWIK_PREFILL_F32",
]


def mean_sd(xs):
    a = np.asarray(xs, dtype=np.float64)
    if a.size == 0:
        return float("nan"), float("nan")
    return float(a.mean()), float(a.std(ddof=1)) if a.size > 1 else 0.0


def parse_modes(text):
    modes = [m.strip() for m in text.split(",") if m.strip()]
    bad = [m for m in modes if m not in MODE_ENV]
    if bad:
        raise SystemExit(f"unknown modes: {bad}; allowed: {sorted(MODE_ENV)}")
    return modes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="iu8,qkvg,fp16,q8_1")
    ap.add_argument("--langs", default="ko,en,code")
    ap.add_argument("--limit-per-lang", type=int, default=0)
    ap.add_argument("--prompt-ids", default="")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--stop-eos", action="store_true",
                    help="stop early on EOS (off by default so every prompt generates the same count)")
    ap.add_argument("--binary", default=BIN)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--draft", default=DRAFT)
    ap.add_argument("--out", default="")
    ap.add_argument("--spec-prof", action="store_true", default=True,
                    help="set SWIK_SPEC_PROF=1 (default true, needed for verify times)")
    ap.add_argument("--no-spec-prof", dest="spec_prof", action="store_false")
    args = ap.parse_args()
    if not args.model or not args.draft:
        ap.error("set SWIK_MODEL and SWIK_DRAFT, or pass --model and --draft")

    modes = parse_modes(args.modes)
    if not os.path.exists(args.binary):
        raise SystemExit(f"missing {args.binary}; build the binary first")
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

    records = []
    started = time.time()
    total_runs = len(modes) * len(prompts) * args.runs
    run_idx = 0
    for mode in modes:
        env = os.environ.copy()
        for key in CLEAR_ENV:
            env.pop(key, None)
        env.update(MODE_ENV[mode])
        if args.spec_prof:
            env["SWIK_SPEC_PROF"] = "1"
        else:
            env.pop("SWIK_SPEC_PROF", None)

        for prompt in prompts:
            pid = prompt["id"]
            tok_file = os.path.join(TOKENS, f"{pid}.txt")
            if not os.path.exists(tok_file):
                raise SystemExit(f"missing {tok_file}")
            tokstr = open(tok_file).read().strip().replace("\n", ",")
            runs = []
            for r in range(args.runs):
                run_idx += 1
                cmd = [
                    args.binary, "-m", args.model,
                    "--tokens", tokstr,
                    "-n", str(args.max_tokens),
                    "--draft", args.draft,
                ]
                if args.stop_eos:
                    cmd.append("--stop-eos")
                t0 = time.time()
                res = subprocess.run(cmd, env=env, stdout=subprocess.PIPE,
                                     stderr=subprocess.PIPE, text=True)
                wall = time.time() - t0
                if res.returncode != 0:
                    print(f"FAILED {mode} {pid} run {r}: rc={res.returncode}", file=sys.stderr)
                    print(res.stderr[-3000:], file=sys.stderr)
                    raise SystemExit(res.returncode)
                m = DECODE_RE.search(res.stderr)
                if not m:
                    print(f"PARSE FAIL {mode} {pid} run {r}", file=sys.stderr)
                    print(res.stderr[-3000:], file=sys.stderr)
                    raise SystemExit(1)
                pm = PROF_RE.search(res.stderr)
                rec = {
                    "mode": mode,
                    "id": pid,
                    "lang": prompt["lang"],
                    "run": r,
                    "tok_s": float(m.group(3)),
                    "decode_s": float(m.group(2)),
                    "generated": int(m.group(1)),
                    "rounds": int(m.group(4)),
                    "suffix_rounds": int(m.group(5)),
                    "accepted": int(m.group(6)),
                    "drafted": int(m.group(7)),
                    "mtp": float(m.group(8)),
                    "wall_s": wall,
                }
                if pm:
                    rec["propose_ms"] = float(pm.group(1))
                    rec["verify_ms"] = float(pm.group(2))
                    rec["ingest_ms"] = float(pm.group(3))
                    rec["total_ms"] = float(pm.group(4))
                runs.append(rec)
                print(
                    f"[{run_idx:3d}/{total_runs}] {mode:5s} {pid:7s} "
                    f"tok/s={rec['tok_s']:.2f} mtp={rec['mtp']:.2f} "
                    f"verify={rec.get('verify_ms', float('nan')):.2f}ms wall={wall:.2f}s",
                    flush=True,
                )
            # One record per prompt/mode/run; aggregate also over runs.
            records.extend(runs)

    summary = {}
    for mode in modes:
        mrecs = [r for r in records if r["mode"] == mode]
        if not mrecs:
            continue
        summary[mode] = {
            "n_runs": len(mrecs),
            "tok_s_mean": mean_sd([r["tok_s"] for r in mrecs])[0],
            "tok_s_sd": mean_sd([r["tok_s"] for r in mrecs])[1],
            "mtp_mean": mean_sd([r["mtp"] for r in mrecs])[0],
            "mtp_sd": mean_sd([r["mtp"] for r in mrecs])[1],
            "verify_ms_mean": mean_sd([r["verify_ms"] for r in mrecs if "verify_ms" in r])[0],
            "verify_ms_sd": mean_sd([r["verify_ms"] for r in mrecs if "verify_ms" in r])[1],
            "by_lang": {},
        }
        for lang in sorted(langs):
            lrecs = [r for r in mrecs if r["lang"] == lang]
            if not lrecs:
                continue
            summary[mode]["by_lang"][lang] = {
                "n_runs": len(lrecs),
                "tok_s_mean": mean_sd([r["tok_s"] for r in lrecs])[0],
                "tok_s_sd": mean_sd([r["tok_s"] for r in lrecs])[1],
                "mtp_mean": mean_sd([r["mtp"] for r in lrecs])[0],
                "mtp_sd": mean_sd([r["mtp"] for r in lrecs])[1],
                "verify_ms_mean": mean_sd([r["verify_ms"] for r in lrecs if "verify_ms" in r])[0],
            }
    print("\n=== Aggregate (per-run averages) ===")
    for mode, s in summary.items():
        print(
            f"{mode:5s} n={s['n_runs']:3d} tok/s={s['tok_s_mean']:.2f}±{s['tok_s_sd']:.2f} "
            f"mtp={s['mtp_mean']:.3f}±{s['mtp_sd']:.3f} verify={s['verify_ms_mean']:.2f}ms"
        )
        for lang, ls in s["by_lang"].items():
            print(
                f"      {lang:4s} n={ls['n_runs']:3d} tok/s={ls['tok_s_mean']:.2f}±{ls['tok_s_sd']:.2f} "
                f"mtp={ls['mtp_mean']:.3f}±{ls['mtp_sd']:.3f} verify={ls['verify_ms_mean']:.2f}ms"
            )
    payload = {
        "model": args.model,
        "draft": args.draft,
        "max_tokens": args.max_tokens,
        "stop_eos": args.stop_eos,
        "runs_per_prompt": args.runs,
        "prompt_count": len(prompts),
        "elapsed_s": time.time() - started,
        "summary": summary,
        "records": records,
    }
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        json.dump(payload, open(args.out, "w"), indent=1)
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
