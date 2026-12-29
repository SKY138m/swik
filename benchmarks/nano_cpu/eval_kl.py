#!/usr/bin/env python3
"""Evaluate llama.cpp reference logits against GPU logits.

Each reference directory contains:

    tokens.json            prompt/answer/all token lists and token counts
    logits_b1.swiklog      llama.cpp reference logits with batch size 1
    logits_b32.swiklog     llama.cpp reference logits with batch size 32
    logits_gpu.swiklog     GPU logits to compare against (default name)

Only answer-token positions are evaluated.  If prompt_len is the number of
prompt tokens, position prompt_len - 1 predicts answer token 0, position
prompt_len predicts answer token 1, and so on; the final answer token is
predicted at position n_total - 2.  The last row (position n_total - 1) is not
used because its predicted next token is outside the generated answer.

For each prompt the script reports mean KL(b1||gpu), mean KL(b32||gpu), and the
llama.cpp self-noise KL(b1||b32) and KL(b32||b1), ratios against the matching
self-noise term, and top-1 agreement.  It also prints token-weighted means and
per-prompt means.  The script only reads files; it never runs the GPU model and
never prints generated answer text.

The GPU logits file defaults to <reference_dir>/logits_gpu.swiklog.  Use
--gpu-logits PATH to use one explicit file (for example a self-test file), or
--gpu-logits-name NAME to change the per-directory filename.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np


DEFAULT_GPU_NAME = "logits_gpu.swiklog"
SWIKLOG_MAGIC = b"SWIKLOG1"


class EvalError(RuntimeError):
    pass


def read_swiklog1(path: Path):
    """Return (token_ids, logits) from a little-endian SWIKLOG1 file."""
    if not path.is_file():
        raise EvalError(f"missing logits file: {path}")
    data = path.read_bytes()
    if len(data) < 20:
        raise EvalError(f"{path}: shorter than the 20-byte SWIKLOG1 header")
    if data[:8] != SWIKLOG_MAGIC:
        raise EvalError(f"{path}: bad SWIKLOG1 magic")
    version, n_tokens, n_vocab = np.frombuffer(data, dtype="<u4", count=3, offset=8)
    version = int(version)
    n_tokens = int(n_tokens)
    n_vocab = int(n_vocab)
    if version != 1:
        raise EvalError(f"{path}: unsupported SWIKLOG1 version {version}")
    if n_tokens <= 0 or n_vocab <= 0:
        raise EvalError(f"{path}: invalid n_tokens={n_tokens} n_vocab={n_vocab}")
    expected = 20 + 4 * n_tokens + 4 * n_tokens * n_vocab
    if len(data) != expected:
        raise EvalError(
            f"{path}: size {len(data)} does not match n_tokens={n_tokens} "
            f"n_vocab={n_vocab} (expected {expected})"
        )
    ids = np.frombuffer(data, dtype="<i4", count=n_tokens, offset=20).astype(np.int64)
    offset = 20 + 4 * n_tokens
    logits = np.frombuffer(data, dtype="<f4", count=n_tokens * n_vocab, offset=offset).reshape(
        n_tokens, n_vocab
    )
    return ids, logits


def read_tokens(path: Path):
    """Read and validate the token lists needed for answer-position evaluation."""
    if not path.is_file():
        raise EvalError(f"missing tokens file: {path}")
    try:
        data = json.loads(path.read_text())
    except Exception as exc:
        raise EvalError(f"{path}: cannot parse JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalError(f"{path}: top-level JSON value is not an object")

    token_lists = {}
    for key in ("prompt_tokens", "answer_tokens", "all_tokens"):
        if key not in data:
            raise EvalError(f"{path}: missing key {key}")
        value = data[key]
        if not isinstance(value, list) or any(
            not isinstance(x, int) or isinstance(x, bool) for x in value
        ):
            raise EvalError(f"{path}: {key} must be a list of integers")
        token_lists[key] = value

    prompt_tokens = token_lists["prompt_tokens"]
    answer_tokens = token_lists["answer_tokens"]
    all_tokens = token_lists["all_tokens"]

    if len(prompt_tokens) == 0:
        raise EvalError(f"{path}: prompt_tokens is empty")
    if len(answer_tokens) == 0:
        raise EvalError(f"{path}: answer_tokens is empty; nothing to evaluate")
    if all_tokens != prompt_tokens + answer_tokens:
        raise EvalError(f"{path}: all_tokens != prompt_tokens + answer_tokens")
    if any(x < 0 for x in all_tokens):
        raise EvalError(f"{path}: negative token id in tokens.json")

    n_prompt = len(prompt_tokens)
    n_answer = len(answer_tokens)
    n_total = len(all_tokens)
    for key, expected in (
        ("n_prompt_tokens", n_prompt),
        ("n_answer_tokens", n_answer),
        ("n_total_tokens", n_total),
    ):
        if key in data and data[key] != expected:
            raise EvalError(f"{path}: {key}={data[key]} does not match token list length {expected}")

    n_vocab = data.get("n_vocab")
    if n_vocab is not None:
        if not isinstance(n_vocab, int) or isinstance(n_vocab, bool) or n_vocab <= 0:
            raise EvalError(f"{path}: invalid n_vocab")
    if n_vocab is not None and any(x >= n_vocab for x in all_tokens):
        raise EvalError(f"{path}: token id out of range for n_vocab={n_vocab}")

    return {
        "prompt_tokens": prompt_tokens,
        "answer_tokens": answer_tokens,
        "all_tokens": all_tokens,
        "n_prompt": n_prompt,
        "n_answer": n_answer,
        "n_total": n_total,
        "n_vocab": n_vocab,
    }


def log_softmax(x):
    """Row-wise log-softmax in float64, shifted for numerical stability."""
    m = np.max(x, axis=-1, keepdims=True)
    shifted = x - m
    lse = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - lse


def safe_ratio(numerator: float, denominator: float) -> float:
    if denominator > 0.0:
        return numerator / denominator
    if numerator == 0.0:
        return 0.0
    return math.inf


def validate_logits(label: str, path: Path, ids, logits, tokens, n_vocab_ref):
    if logits.shape[0] != tokens["n_total"]:
        raise EvalError(
            f"{label} ({path}): n_tokens={logits.shape[0]} does not match "
            f"tokens.json n_total={tokens['n_total']}"
        )
    if n_vocab_ref is not None and logits.shape[1] != n_vocab_ref:
        raise EvalError(
            f"{label} ({path}): n_vocab={logits.shape[1]} does not match {n_vocab_ref}"
        )
    if ids.tolist() != tokens["all_tokens"]:
        raise EvalError(
            f"{label} ({path}): SWIKLOG1 token ids do not match tokens.json all_tokens"
        )
    if any(x < 0 or x >= logits.shape[1] for x in tokens["all_tokens"]):
        raise EvalError(f"{label} ({path}): token id out of range for n_vocab={logits.shape[1]}")
    if not np.isfinite(logits).all():
        raise EvalError(f"{label} ({path}): logits contain non-finite values")


def evaluate_dir(directory: Path, prompt_id: str, gpu_logits_path: Path):
    tokens = read_tokens(directory / "tokens.json")
    b1_path = directory / "logits_b1.swiklog"
    b32_path = directory / "logits_b32.swiklog"

    ids_b1, logits_b1 = read_swiklog1(b1_path)
    ids_b32, logits_b32 = read_swiklog1(b32_path)
    ids_gpu, logits_gpu = read_swiklog1(gpu_logits_path)

    n_vocab_ref = tokens["n_vocab"]
    if n_vocab_ref is None:
        n_vocab_ref = int(logits_b1.shape[1])

    validate_logits("b1", b1_path, ids_b1, logits_b1, tokens, n_vocab_ref)
    validate_logits("b32", b32_path, ids_b32, logits_b32, tokens, n_vocab_ref)
    validate_logits("gpu", gpu_logits_path, ids_gpu, logits_gpu, tokens, n_vocab_ref)

    n_prompt = tokens["n_prompt"]
    n_answer = tokens["n_answer"]
    n_total = tokens["n_total"]
    target = n_prompt - 1
    if target < 0 or target + n_answer > n_total - 1:
        raise EvalError(
            f"{prompt_id}: invalid answer-position range target={target} "
            f"n_answer={n_answer} n_total={n_total}"
        )

    # Answer positions: target predicts answer token 0; the last answer token
    # is predicted at n_total - 2.  The final position row is not used.
    rows = slice(target, n_total - 1)
    a = logits_b1[rows].astype(np.float64)
    b = logits_b32[rows].astype(np.float64)
    g = logits_gpu[rows].astype(np.float64)
    if a.shape[0] != n_answer or b.shape[0] != n_answer or g.shape[0] != n_answer:
        raise EvalError(f"{prompt_id}: answer row count mismatch")

    la = log_softmax(a)
    lb = log_softmax(b)
    lg = log_softmax(g)
    pa = np.exp(la)
    pb = np.exp(lb)

    kl_b1_gpu = np.sum(pa * (la - lg), axis=-1)
    kl_b32_gpu = np.sum(pb * (lb - lg), axis=-1)
    kl_b1_b32 = np.sum(pa * (la - lb), axis=-1)
    kl_b32_b1 = np.sum(pb * (lb - la), axis=-1)

    for name, values in (
        ("KL(b1||gpu)", kl_b1_gpu),
        ("KL(b32||gpu)", kl_b32_gpu),
        ("KL(b1||b32)", kl_b1_b32),
        ("KL(b32||b1)", kl_b32_b1),
    ):
        if not np.isfinite(values).all():
            raise EvalError(f"{prompt_id}: non-finite {name}")

    true_tokens = np.asarray(tokens["answer_tokens"], dtype=np.int64)
    if len(true_tokens) != n_answer:
        raise EvalError(f"{prompt_id}: internal answer token length mismatch")

    arg_b1 = np.argmax(a, axis=-1)
    arg_b32 = np.argmax(b, axis=-1)
    arg_gpu = np.argmax(g, axis=-1)

    metrics = {
        "prompt_id": prompt_id,
        "reference_dir": str(directory),
        "n_prompt_tokens": n_prompt,
        "n_answer_tokens": n_answer,
        "n_total_tokens": n_total,
        "target_position": target,
        "kl_b1_gpu": float(np.mean(kl_b1_gpu)),
        "kl_b32_gpu": float(np.mean(kl_b32_gpu)),
        "kl_b1_b32": float(np.mean(kl_b1_b32)),
        "kl_b32_b1": float(np.mean(kl_b32_b1)),
        "ratio_b1_gpu_over_b1_b32": safe_ratio(
            float(np.mean(kl_b1_gpu)), float(np.mean(kl_b1_b32))
        ),
        "ratio_b32_gpu_over_b32_b1": safe_ratio(
            float(np.mean(kl_b32_gpu)), float(np.mean(kl_b32_b1))
        ),
        "top1_agree_b1_gpu": int(np.sum(arg_b1 == arg_gpu)),
        "top1_agree_b32_gpu": int(np.sum(arg_b32 == arg_gpu)),
        "top1_agree_b1_b32": int(np.sum(arg_b1 == arg_b32)),
        "top1_true_b1": int(np.sum(arg_b1 == true_tokens)),
        "top1_true_b32": int(np.sum(arg_b32 == true_tokens)),
        "top1_true_gpu": int(np.sum(arg_gpu == true_tokens)),
    }
    token_kl = {
        "kl_b1_gpu": kl_b1_gpu,
        "kl_b32_gpu": kl_b32_gpu,
        "kl_b1_b32": kl_b1_b32,
        "kl_b32_b1": kl_b32_b1,
    }
    return metrics, token_kl


def load_prompt_ids(path: Path):
    """Map reference directories to prompt IDs from prompts.json."""
    mapping = {}
    if not path.exists():
        return mapping
    data = json.loads(path.read_text())
    entries = data if isinstance(data, list) else data.get("prompts", [])
    if not isinstance(entries, list):
        raise EvalError(f"{path}: expected a list of prompts")
    for entry in entries:
        if not isinstance(entry, dict) or "id" not in entry or "reference_dir" not in entry:
            raise EvalError(f"{path}: prompt entry needs id and reference_dir")
        ref = Path(entry["reference_dir"])
        if not ref.is_absolute():
            ref = Path(__file__).resolve().parent.parent.parent / ref
        mapping[ref.resolve()] = str(entry["id"])
        mapping.setdefault(ref.name, str(entry["id"]))
    return mapping


def collect_directories(arguments):
    directories = []
    seen = set()
    for raw in arguments:
        path = Path(raw)
        if not path.is_absolute():
            path = Path.cwd() / path
        if not path.exists():
            raise EvalError(f"path does not exist: {raw}")
        if not path.is_dir():
            raise EvalError(f"not a directory: {raw}")
        if (path / "tokens.json").is_file():
            candidates = [path]
        else:
            candidates = sorted(
                child
                for child in path.iterdir()
                if child.is_dir() and (child / "tokens.json").is_file()
            )
            if not candidates:
                raise EvalError(
                    f"{raw}: not a reference directory and no immediate child "
                    f"directories contain tokens.json"
                )
        for child in candidates:
            resolved = child.resolve()
            if resolved not in seen:
                seen.add(resolved)
                directories.append(resolved)
    return directories


def format_top1(count: int, total: int) -> str:
    if total <= 0:
        return "0/0"
    return f"{count}/{total} ({100.0 * count / total:.1f}%)"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Compare llama.cpp b1/b32 reference logits with GPU logits on "
            "answer positions only. Never runs the GPU model."
        )
    )
    parser.add_argument(
        "reference_dirs",
        nargs="+",
        help=(
            "reference directories (or parent directories whose immediate "
            "children are reference directories)"
        ),
    )
    parser.add_argument(
        "--gpu-logits",
        default=None,
        help=(
            "explicit GPU logits file used for every reference directory "
            "(overrides the per-directory default)"
        ),
    )
    parser.add_argument(
        "--gpu-logits-name",
        default=DEFAULT_GPU_NAME,
        help=f"per-directory GPU logits filename (default: {DEFAULT_GPU_NAME})",
    )
    parser.add_argument(
        "--prompts-json",
        default=str(Path(__file__).with_name("prompts.json")),
        help=(
            "prompt ID mapping file; reference_dirs not listed fall back to "
            "their directory basename"
        ),
    )
    args = parser.parse_args(argv)

    if args.gpu_logits is not None and args.gpu_logits_name != DEFAULT_GPU_NAME:
        parser.error("--gpu-logits and --gpu-logits-name cannot be combined")

    try:
        prompt_map = load_prompt_ids(Path(args.prompts_json))
        directories = collect_directories(args.reference_dirs)
        if not directories:
            raise EvalError("no reference directories to evaluate")

        rows = []
        token_kls = []
        for directory in directories:
            prompt_id = prompt_map.get(directory.resolve()) or prompt_map.get(directory.name)
            if prompt_id is None:
                prompt_id = directory.name
            if args.gpu_logits is not None:
                gpu_path = Path(args.gpu_logits)
                if not gpu_path.is_absolute():
                    gpu_path = Path.cwd() / gpu_path
            else:
                gpu_path = directory / args.gpu_logits_name
            metrics, token_kl = evaluate_dir(directory, prompt_id, gpu_path)
            rows.append(metrics)
            token_kls.append(token_kl)

        total_tokens = sum(row["n_answer_tokens"] for row in rows)

        print(
            "answer positions: first prediction at prompt_len - 1; "
            "last row (n_total - 1) excluded"
        )
        header = (
            f"{'prompt_id':<16} {'n_prompt':>8} {'n_answer':>8} "
            f"{'KL(b1||gpu)':>13} {'KL(b32||gpu)':>13} "
            f"{'KL(b1||b32)':>13} {'KL(b32||b1)':>13} "
            f"{'ratio_b1':>10} {'ratio_b32':>10} "
            f"{'top1_b1/gpu':>14} {'top1_b32/gpu':>14} {'top1_b1/b32':>13}"
        )
        print(header)
        for row in rows:
            print(
                f"{row['prompt_id']:<16} {row['n_prompt_tokens']:>8} "
                f"{row['n_answer_tokens']:>8} "
                f"{row['kl_b1_gpu']:>13.9g} {row['kl_b32_gpu']:>13.9g} "
                f"{row['kl_b1_b32']:>13.9g} {row['kl_b32_b1']:>13.9g} "
                f"{row['ratio_b1_gpu_over_b1_b32']:>10.5g} "
                f"{row['ratio_b32_gpu_over_b32_b1']:>10.5g} "
                f"{row['top1_agree_b1_gpu']:>6}/{row['n_answer_tokens']:<7} "
                f"{row['top1_agree_b32_gpu']:>6}/{row['n_answer_tokens']:<7} "
                f"{row['top1_agree_b1_b32']:>6}/{row['n_answer_tokens']:<6}"
            )

        # Token-weighted means: concatenate per-token KL values across prompts.
        all_kl = {
            key: np.concatenate([d[key] for d in token_kls]) for key in token_kls[0]
        }
        tw = {
            "n_prompts": len(rows),
            "n_answer_tokens": total_tokens,
            "kl_b1_gpu": float(np.mean(all_kl["kl_b1_gpu"])),
            "kl_b32_gpu": float(np.mean(all_kl["kl_b32_gpu"])),
            "kl_b1_b32": float(np.mean(all_kl["kl_b1_b32"])),
            "kl_b32_b1": float(np.mean(all_kl["kl_b32_b1"])),
        }
        tw["ratio_b1"] = safe_ratio(tw["kl_b1_gpu"], tw["kl_b1_b32"])
        tw["ratio_b32"] = safe_ratio(tw["kl_b32_gpu"], tw["kl_b32_b1"])
        for key in (
            "top1_agree_b1_gpu",
            "top1_agree_b32_gpu",
            "top1_agree_b1_b32",
            "top1_true_b1",
            "top1_true_b32",
            "top1_true_gpu",
        ):
            tw[key] = int(sum(row[key] for row in rows))

        pm = {
            "n_prompts": len(rows),
            "kl_b1_gpu": float(np.mean([row["kl_b1_gpu"] for row in rows])),
            "kl_b32_gpu": float(np.mean([row["kl_b32_gpu"] for row in rows])),
            "kl_b1_b32": float(np.mean([row["kl_b1_b32"] for row in rows])),
            "kl_b32_b1": float(np.mean([row["kl_b32_b1"] for row in rows])),
            "ratio_b1": float(
                np.mean([row["ratio_b1_gpu_over_b1_b32"] for row in rows])
            ),
            "ratio_b32": float(
                np.mean([row["ratio_b32_gpu_over_b32_b1"] for row in rows])
            ),
        }
        for key in (
            "top1_agree_b1_gpu",
            "top1_agree_b32_gpu",
            "top1_agree_b1_b32",
            "top1_true_b1",
            "top1_true_b32",
            "top1_true_gpu",
        ):
            pm[key + "_rate"] = float(
                np.mean([row[key] / row["n_answer_tokens"] for row in rows])
            )

        print()
        print(
            f"token-weighted means (n_prompts={tw['n_prompts']}, "
            f"n_answer_tokens={tw['n_answer_tokens']}):"
        )
        print(
            f"  KL(b1||gpu)={tw['kl_b1_gpu']:.9g} "
            f"KL(b32||gpu)={tw['kl_b32_gpu']:.9g} "
            f"KL(b1||b32)={tw['kl_b1_b32']:.9g} "
            f"KL(b32||b1)={tw['kl_b32_b1']:.9g} "
            f"ratio_b1={tw['ratio_b1']:.5g} ratio_b32={tw['ratio_b32']:.5g}"
        )
        print(
            "  "
            f"top1_b1/gpu={format_top1(tw['top1_agree_b1_gpu'], total_tokens)} "
            f"top1_b32/gpu={format_top1(tw['top1_agree_b32_gpu'], total_tokens)} "
            f"top1_b1/b32={format_top1(tw['top1_agree_b1_b32'], total_tokens)} "
            f"top1_true_b1={format_top1(tw['top1_true_b1'], total_tokens)} "
            f"top1_true_b32={format_top1(tw['top1_true_b32'], total_tokens)} "
            f"top1_true_gpu={format_top1(tw['top1_true_gpu'], total_tokens)}"
        )
        print(f"per-prompt means (n_prompts={pm['n_prompts']}):")
        print(
            f"  KL(b1||gpu)={pm['kl_b1_gpu']:.9g} "
            f"KL(b32||gpu)={pm['kl_b32_gpu']:.9g} "
            f"KL(b1||b32)={pm['kl_b1_b32']:.9g} "
            f"KL(b32||b1)={pm['kl_b32_b1']:.9g} "
            f"ratio_b1={pm['ratio_b1']:.5g} ratio_b32={pm['ratio_b32']:.5g}"
        )
        print(
            "  "
            f"top1_b1/gpu={pm['top1_agree_b1_gpu_rate']:.4f} "
            f"top1_b32/gpu={pm['top1_agree_b32_gpu_rate']:.4f} "
            f"top1_b1/b32={pm['top1_agree_b1_b32_rate']:.4f} "
            f"top1_true_b1={pm['top1_true_b1_rate']:.4f} "
            f"top1_true_b32={pm['top1_true_b32_rate']:.4f} "
            f"top1_true_gpu={pm['top1_true_gpu_rate']:.4f}"
        )
        return 0
    except (EvalError, OSError, ValueError) as exc:
        print(f"eval_kl.py: error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
