#!/usr/bin/env python3
"""Grade the 20-question runs and compare IQ2_S with IQ3_S.

Only metrics and correctness are printed/written; model text stays in the
per-run metadata JSON files.  The grader reads `final_answer` and `thinking`,
which expert_record already split from the two thinking markers.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
REPORT = HERE / "quality_report.json"
MARKDOWN = HERE / "quality_report.md"


def load_questions() -> list[dict]:
    return json.loads((HERE / "questions.json").read_text(encoding="utf-8"))["questions"]


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    if blocks:
        return blocks[-1].strip() + "\n"
    return text.strip() + "\n"


def grade(q: dict, final_answer: str) -> tuple[bool, str]:
    check = q["check"]
    kind = check["type"]
    text = final_answer.strip()
    if not text:
        return False, "empty answer"
    low = text.lower()
    if kind == "keywords":
        for token in check.get("all", []):
            if token.lower() not in low:
                return False, f"missing {token!r}"
        any_of = check.get("any_of", [])
        need_any = check.get("min_any", 0)
        if any_of:
            hit = sum(1 for t in any_of if t.lower() in low)
            if hit < need_any:
                return False, f"only {hit}/{need_any} optional keywords"
        if len(text) < check.get("min_chars", 0):
            return False, f"too short ({len(text)} chars)"
        return True, "ok"
    if kind == "regex":
        if re.search(check["pattern"], text, re.I | re.S):
            return True, "ok"
        return False, "regex did not match"
    if kind == "json":
        try:
            start = text.find("{")
            end = text.rfind("}")
            obj = json.loads(text[start : end + 1])
        except Exception as exc:  # noqa: BLE001
            return False, f"invalid json: {exc}"
        if not isinstance(obj, dict):
            return False, "json is not an object"
        for key in check.get("required_keys", []):
            if key not in obj:
                return False, f"missing key {key}"
        for key, n in check.get("list_len", {}).items():
            if not isinstance(obj.get(key), list) or len(obj[key]) != n:
                return False, f"{key} is not a list of {n}"
        return True, "ok"
    if kind == "code":
        code = extract_code(text)
        tests = check.get("tests", "")
        try:
            with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
                f.write(code + "\n" + tests)
                path = f.name
            res = subprocess.run(
                [sys.executable, path], capture_output=True, text=True, timeout=15
            )
            Path(path).unlink(missing_ok=True)
        except subprocess.TimeoutExpired:
            return False, "tests timed out"
        except Exception as exc:  # noqa: BLE001
            return False, f"test run failed: {exc}"
        if res.returncode == 0:
            return True, "ok"
        return False, f"tests failed: {res.stderr.strip().splitlines()[-1] if res.stderr else 'rc'}"
    if kind == "tool":
        calls = re.findall(
            r"\[TOOL_CALLS\]\s*([A-Za-z0-9_]+)\s*\[ARGS\]\s*(\{.*?\})",
            text,
            re.S,
        )
        if not calls:
            return False, "no tool call"
        for name, args_text in calls:
            if name != check["name"]:
                continue
            low_args = args_text.lower()
            if all(t.lower() in low_args for t in check.get("args_contains", [])):
                any_args = check.get("args_any", [])
                if not any_args or any(t.lower() in low_args for t in any_args):
                    return True, "ok"
        return False, "tool call did not match arguments"
    raise ValueError(f"unknown check type: {kind}")


def repeat_metrics(text: str) -> dict:
    words = re.findall(r"\w+", text.lower())
    dup_text = {}
    for n in (6, 8):
        grams = [tuple(words[i : i + n]) for i in range(max(0, len(words) - n + 1))]
        dup_text[f"ngram{n}_dup"] = (
            round(1.0 - len(set(grams)) / len(grams), 4) if grams else 0.0
        )
    sentences = [
        s.strip().lower()
        for s in re.split(r"[.!?。\n]+", text)
        if len(s.strip()) >= 25
    ]
    dup_text["sentence_dup"] = (
        round(1.0 - len(set(sentences)) / len(sentences), 4) if sentences else 0.0
    )
    lines = [ln.strip().lower() for ln in text.splitlines() if len(ln.strip()) >= 15]
    dup_text["line_dup"] = (
        round(1.0 - len(set(lines)) / len(lines), 4) if len(lines) >= 2 else 0.0
    )
    return dup_text


def analyze(meta: dict, q: dict) -> dict:
    final = meta.get("final_answer", "")
    thinking = meta.get("thinking", "")
    ok, reason = grade(q, final)
    out = {
        "correct": ok,
        "reason": reason,
        "n_prompt_tokens": meta.get("n_prompt_tokens"),
        "n_generated_tokens": meta.get("n_generated_tokens"),
        "thinking_tokens": meta.get("thinking_tokens"),
        "final_tokens": meta.get("final_tokens"),
        "thinking_closed": meta.get("thinking_closed"),
        "stop_reason": meta.get("stop_reason"),
        "final_chars": len(final.strip()),
        "thinking_chars": len(thinking.strip()),
        "repeat_final": repeat_metrics(final),
        "repeat_thinking": repeat_metrics(thinking),
        "run": meta.get("run", {}),
    }
    return out


def mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.mean(xs), 2) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--models", default="iq2s,iq3s")
    ap.add_argument("--out", default=str(REPORT))
    ap.add_argument("--markdown", default=str(MARKDOWN))
    args = ap.parse_args()
    questions = load_questions()
    seeds = [int(x) for x in args.seeds.split(",")]
    models = [x.strip() for x in args.models.split(",") if x.strip()]

    per_run: dict[str, dict[str, dict]] = {}
    missing = []
    for model in models:
        per_run[model] = {}
        for q in questions:
            per_run[model][q["id"]] = []
            for seed in seeds:
                path = RUNS / model / f"{q['id']}-s{seed}.meta.json"
                if not path.exists():
                    missing.append(str(path))
                    continue
                meta = json.loads(path.read_text(encoding="utf-8"))
                info = analyze(meta, q)
                info["seed"] = seed
                per_run[model][q["id"]].append(info)
    if missing:
        print(f"missing {len(missing)} runs, first: {missing[0]}", file=sys.stderr)

    summary: dict = {"questions": {}, "models": {}}
    for model in models:
        all_runs = [r for qid in per_run[model] for r in per_run[model][qid]]
        summary["models"][model] = {
            "runs": len(all_runs),
            "correct": sum(1 for r in all_runs if r["correct"]),
            "correct_total": len(all_runs),
            "mean_generated_tokens": mean([r["n_generated_tokens"] for r in all_runs]),
            "mean_thinking_tokens": mean([r["thinking_tokens"] for r in all_runs]),
            "mean_final_tokens": mean([r["final_tokens"] for r in all_runs]),
            "thinking_not_closed": sum(1 for r in all_runs if not r["thinking_closed"]),
            "length_stops": sum(1 for r in all_runs if r["stop_reason"] == "length"),
            "correct_excluding_length_stops": sum(
                1 for r in all_runs if r["stop_reason"] != "length" and r["correct"]
            ),
            "judgeable_excluding_length_stops": sum(
                1 for r in all_runs if r["stop_reason"] != "length"
            ),
            "stop_reasons": dict(Counter(r["stop_reason"] for r in all_runs)),
            "mean_elapsed_sec": mean([r["run"].get("elapsed_sec") for r in all_runs]),
            "min_vram_free_mb": min(
                (
                    r["run"].get("vram_min_free_mb")
                    for r in all_runs
                    if r["run"].get("vram_min_free_mb") is not None
                ),
                default=None,
            ),
        }

    for q in questions:
        qid = q["id"]
        qsum: dict = {"id": qid, "lang": q["lang"], "category": q["category"], "models": {}}
        for model in models:
            runs = per_run[model][qid]
            if not runs:
                continue
            qsum["models"][model] = {
                "correct": sum(1 for r in runs if r["correct"]),
                "n": len(runs),
                "reasons": [r["reason"] for r in runs],
                "mean_generated_tokens": mean([r["n_generated_tokens"] for r in runs]),
                "mean_thinking_tokens": mean([r["thinking_tokens"] for r in runs]),
                "mean_final_tokens": mean([r["final_tokens"] for r in runs]),
                "mean_final_chars": mean([r["final_chars"] for r in runs]),
                "mean_thinking_chars": mean([r["thinking_chars"] for r in runs]),
                "thinking_closed": sum(1 for r in runs if r["thinking_closed"]),
                "length_stops": sum(1 for r in runs if r["stop_reason"] == "length"),
                "max_repeat_final": {
                    k: max(r["repeat_final"][k] for r in runs)
                    for k in runs[0]["repeat_final"]
                },
                "max_repeat_thinking": {
                    k: max(r["repeat_thinking"][k] for r in runs)
                    for k in runs[0]["repeat_thinking"]
                },
            }
        summary["questions"][qid] = qsum

    # Comparison flags.
    flags = {
        "thinking_double_longer": [],
        "repetition": [],
        "length_incomplete": [],
        "length_stops": [],
    }
    for q in questions:
        qid = q["id"]
        a = per_run.get("iq2s", {}).get(qid, [])
        b = per_run.get("iq3s", {}).get(qid, [])
        if a and b:
            ta = mean([r["thinking_tokens"] for r in a])
            tb = mean([r["thinking_tokens"] for r in b])
            if ta is not None and tb is not None and tb > 0 and ta / tb >= 2.0:
                flags["thinking_double_longer"].append(
                    {"id": qid, "iq2s": ta, "iq3s": tb, "ratio": round(ta / tb, 2)}
                )
        for model, runs in (("iq2s", a), ("iq3s", b)):
            for r in runs:
                if (
                    r["repeat_final"]["ngram6_dup"] >= 0.25
                    or r["repeat_final"]["sentence_dup"] >= 0.25
                    or r["repeat_final"]["line_dup"] >= 0.5
                    or r["repeat_thinking"]["ngram6_dup"] >= 0.35
                    or r["repeat_thinking"]["sentence_dup"] >= 0.35
                ):
                    flags["repetition"].append(
                        {
                            "id": qid,
                            "model": model,
                            "seed": r["seed"],
                            "final": r["repeat_final"],
                            "thinking": r["repeat_thinking"],
                        }
                    )
        all_runs = a + b
        if any(not r["thinking_closed"] for r in all_runs):
            flags["length_incomplete"].append(
                {
                    "id": qid,
                    "not_closed": sum(1 for r in all_runs if not r["thinking_closed"]),
                    "n": len(all_runs),
                }
            )
        if any(r["stop_reason"] == "length" for r in all_runs):
            flags["length_stops"].append(
                {
                    "id": qid,
                    "iq2s": sum(1 for r in a if r["stop_reason"] == "length"),
                    "iq3s": sum(1 for r in b if r["stop_reason"] == "length"),
                    "n_per_model": len(seeds),
                }
            )
    summary["flags"] = flags
    summary["per_run"] = per_run

    out = Path(args.out)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    # Markdown table (metrics only, no model text).
    lines = [
        "# Expert-usage quality check",
        "",
        f"Questions: {len(questions)}; samples per model: {len(seeds)}",
        "",
        "| Model | Correct | Mean generated tokens | Mean thinking tokens | Mean final tokens | Mean seconds | Min free VRAM MiB |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for model in models:
        s = summary["models"][model]
        lines.append(
            f"| {model} | {s['correct']}/{s['correct_total']} | {s['mean_generated_tokens']} | "
            f"{s['mean_thinking_tokens']} | {s['mean_final_tokens']} | {s['mean_elapsed_sec']} | "
            f"{s['min_vram_free_mb']} |"
        )
    lines += [
        "",
        "Correct excluding runs stopped at max tokens: "
        + "; ".join(
            f"{model} {summary['models'][model]['correct_excluding_length_stops']}/"
            f"{summary['models'][model]['judgeable_excluding_length_stops']}"
            for model in models
        ),
    ]
    lines += [
        "",
        "| Question | Category | IQ2_S correct | IQ3_S correct | IQ2_S tokens | IQ3_S tokens | IQ2_S thinking | IQ3_S thinking |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for q in questions:
        qid = q["id"]
        row = [qid, q["category"]]
        for model in models:
            s = summary["questions"][qid]["models"].get(model, {})
            row.append(f"{s.get('correct', 0)}/{s.get('n', 0)}")
        for model in models:
            s = summary["questions"][qid]["models"].get(model, {})
            row.append(str(s.get("mean_generated_tokens")))
        for model in models:
            s = summary["questions"][qid]["models"].get(model, {})
            row.append(str(s.get("mean_thinking_tokens")))
        lines.append("| " + " | ".join(row) + " |")
    lines += ["", "## Flags", ""]
    lines.append(f"- thinking >= 2x longer in IQ2_S: {flags['thinking_double_longer']}")
    lines.append(f"- repetition candidates: {len(flags['repetition'])}")
    lines.append(f"- thinking not closed: {flags['length_incomplete']}")
    lines.append(f"- stopped at max tokens: {flags['length_stops']}")
    Path(args.markdown).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"models": summary["models"], "flags": flags}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
