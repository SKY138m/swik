#!/usr/bin/env python3
"""Run the five-prompt comparison between llama.cpp and nano_cpu.

The script only compares the generated answer tokens.  The prompt text is
user input; the model's continuation is measured by the KL/top-1 check.
It writes local data under runs/nano_cpu/compare (ignored by git).
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np


MODEL = os.environ.get(
    "SWIK_MODEL",
    "models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf",
)
PROMPTS = [
    ("capital_france", "The capital of France is"),
    ("water_symbol", "The chemical symbol for water is"),
    ("first_planet", "The first planet from the Sun is"),
    ("group_lions", "A group of lions is called a"),
    ("sky_blue", "In one sentence, why is the sky blue?"),
]


def read_swiklog1(path: Path):
    data = path.read_bytes()
    if data[:8] != b"SWIKLOG1":
        raise ValueError(f"{path}: bad magic")
    version, n_tokens, n_vocab = np.frombuffer(data, dtype="<u4", count=3, offset=8)
    version = int(version)
    if version != 1:
        raise ValueError(f"{path}: unsupported version {version}")
    n_tokens = int(n_tokens)
    n_vocab = int(n_vocab)
    ids = np.frombuffer(data, dtype="<i4", count=n_tokens, offset=20).astype(np.int64)
    off = 20 + 4 * n_tokens
    logits = np.frombuffer(data, dtype="<f4", count=n_tokens * n_vocab, offset=off).reshape(
        n_tokens, n_vocab
    )
    return ids, logits


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def mean_kl(a, b):
    """Mean KL(P_a || P_b) over the selected rows."""
    pa = softmax(a)
    pb = softmax(b)
    return float(np.mean(np.sum(pa * (np.log(pa + 1e-30) - np.log(pb + 1e-30)), axis=-1)))


def rel_l2(ref, cand):
    return float(np.linalg.norm(ref - cand) / max(np.linalg.norm(ref), 1e-30))


def read_capture(path: Path, name: str, dtype):
    return np.fromfile(path / f"{name}.bin", dtype=dtype)


def run(cmd, log_dir: Path, name: str):
    log_dir.mkdir(parents=True, exist_ok=True)
    log = log_dir / f"{name}.log"
    with log.open("w") as f:
        f.write("$ " + " ".join(str(x) for x in cmd) + "\n")
        f.flush()
        proc = subprocess.run(
            [str(x) for x in cmd],
            stdout=f,
            stderr=subprocess.STDOUT,
            env={**os.environ, "HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": ""},
        )
        f.write(f"\nexit={proc.returncode}\n")
    if proc.returncode != 0:
        raise RuntimeError(f"command failed (exit {proc.returncode}); see {log}")


def compare_prompt(
    prompt_id: str,
    prompt: str,
    out_dir: Path,
    ref_bin: Path,
    cpu_bin: Path,
    model: Path,
    check_prefix: bool,
    reuse_ref: bool,
):
    d = out_dir / prompt_id
    logs = d / "logs"
    d.mkdir(parents=True, exist_ok=True)

    need_ref = not reuse_ref or not (d / "tokens.json").exists()
    if need_ref:
        run(
            [
                ref_bin,
                "generate",
                "--model",
                model,
                "--prompt",
                prompt,
                "--n-gen",
                "8",
                "--out-dir",
                d,
            ],
            logs,
            "generate",
        )
    tokens = json.loads((d / "tokens.json").read_text())
    prompt_tokens = tokens["prompt_tokens"]
    answer_tokens = tokens["answer_tokens"]
    all_tokens = tokens["all_tokens"]
    n_prompt = len(prompt_tokens)
    n_answer = len(answer_tokens)
    n_total = len(all_tokens)
    target = n_prompt - 1
    if answer_tokens != all_tokens[n_prompt:]:
        raise RuntimeError(f"{prompt_id}: answer/all_tokens mismatch")

    if need_ref or not (d / "logits_b1.swiklog").exists():
        run(
            [
                ref_bin,
                "eval",
                "--model",
                model,
                "--tokens-file",
                d / "tokens.json",
                "--batch-size",
                "1",
                "--logits-out",
                d / "logits_b1.swiklog",
            ],
            logs,
            "eval_b1",
        )
    if need_ref or not (d / "logits_b32.swiklog").exists():
        run(
            [
                ref_bin,
                "eval",
                "--model",
                model,
                "--tokens-file",
                d / "tokens.json",
                "--batch-size",
                "32",
                "--logits-out",
                d / "logits_b32.swiklog",
            ],
            logs,
            "eval_b32",
        )
    if need_ref or not (d / "capture_ref" / "manifest.tsv").exists():
        run(
            [
                ref_bin,
                "capture",
                "--model",
                model,
                "--tokens-file",
                d / "tokens.json",
                "--position",
                str(target),
                "--capture-dir",
                d / "capture_ref",
            ],
            logs,
            "capture_ref",
        )
    if need_ref or not (d / "capture_b32" / "manifest.tsv").exists():
        run(
            [
                ref_bin,
                "capture-batch",
                "--model",
                model,
                "--tokens-file",
                d / "tokens.json",
                "--position",
                str(target),
                "--batch-size",
                "32",
                "--capture-dir",
                d / "capture_b32",
            ],
            logs,
            "capture_b32",
        )
    run(
        [
            cpu_bin,
            "-m",
            model,
            "--tokens",
            d / "tokens.json",
            "--logits-from",
            str(target),
            "--logits-out",
            d / "logits_cpu.swiklog",
        ],
        logs,
        "cpu_logits",
    )
    run(
        [
            cpu_bin,
            "-m",
            model,
            "--tokens",
            d / "tokens.json",
            "--capture-at",
            str(target),
            "--capture-dir",
            d / "capture_cpu",
            "--no-logits",
        ],
        logs,
        "cpu_capture",
    )

    # Compare only the generated answer tokens.  Position target predicts
    # answer token 0, target+1 predicts answer token 1, and so on.
    ref_ids, ref_b1 = read_swiklog1(d / "logits_b1.swiklog")
    ref32_ids, ref_b32 = read_swiklog1(d / "logits_b32.swiklog")
    cpu_ids, cpu_logits = read_swiklog1(d / "logits_cpu.swiklog")
    if not (np.array_equal(ref_ids, all_tokens) and np.array_equal(ref32_ids, all_tokens)):
        raise RuntimeError(f"{prompt_id}: reference logits token ids do not match tokens.json")
    if not np.array_equal(cpu_ids, all_tokens):
        raise RuntimeError(f"{prompt_id}: CPU logits token ids do not match tokens.json")
    positions = list(range(target, n_total - 1))
    if len(positions) != n_answer:
        raise RuntimeError(f"{prompt_id}: expected {n_answer} answer positions, got {len(positions)}")
    b1_rows = ref_b1[positions]
    b32_rows = ref_b32[positions]
    cpu_rows = cpu_logits[positions]
    if not np.isfinite(cpu_rows).all():
        raise RuntimeError(f"{prompt_id}: CPU answer logits contain non-finite values")
    true_tokens = np.asarray(all_tokens[target + 1 :], dtype=np.int64)

    kl_b1_b32 = mean_kl(b1_rows, b32_rows)
    kl_b32_b1 = mean_kl(b32_rows, b1_rows)
    kl_cpu_b1 = mean_kl(b1_rows, cpu_rows)
    kl_cpu_b32 = mean_kl(b32_rows, cpu_rows)
    top1_b1 = int(np.sum(np.argmax(b1_rows, axis=1) == np.argmax(cpu_rows, axis=1)))
    top1_b32 = int(np.sum(np.argmax(b32_rows, axis=1) == np.argmax(cpu_rows, axis=1)))
    top1_b1_b32 = int(np.sum(np.argmax(b1_rows, axis=1) == np.argmax(b32_rows, axis=1)))
    true_b1 = int(np.sum(np.argmax(b1_rows, axis=1) == true_tokens))
    true_b32 = int(np.sum(np.argmax(b32_rows, axis=1) == true_tokens))
    true_cpu = int(np.sum(np.argmax(cpu_rows, axis=1) == true_tokens))

    # Layer intermediates.  Both captures are one-token GGML layouts.
    layer_rel = []
    layer_max = []
    layer_self_rel = []
    layer_self_max = []
    batch_meta = {}
    for line in (d / "capture_b32" / "batch_meta.txt").read_text().splitlines():
        key, value = line.split("\t")
        batch_meta[key] = int(value)
    batch_chunk = batch_meta["chunk_size"]
    batch_target = batch_meta["target_index"]
    for il in range(40):
        ref = read_capture(d / "capture_ref", f"l_out-{il}", "<f4")
        cpu = read_capture(d / "capture_cpu", f"l_out-{il}", "<f4")
        batched = read_capture(d / "capture_b32", f"l_out-{il}", "<f4")
        if ref.shape != cpu.shape:
            raise RuntimeError(f"{prompt_id}: l_out-{il} shape {ref.shape} vs {cpu.shape}")
        layer_rel.append(rel_l2(ref, cpu))
        layer_max.append(float(np.abs(ref - cpu).max()))
        batched = batched.reshape(batch_chunk, -1)[batch_target]
        layer_self_rel.append(rel_l2(ref, batched))
        layer_self_max.append(float(np.abs(ref - batched).max()))

    # First MoE layer (block 3): one-expert outputs and router values.
    expert = {}
    for name, dtype in [
        ("ffn_moe_topk-3", "<i4"),
        ("ffn_moe_weights-3", "<f4"),
        ("ffn_moe_up-3", "<f4"),
        ("ffn_moe_down-3", "<f4"),
    ]:
        ref = read_capture(d / "capture_ref", name, dtype)
        cpu = read_capture(d / "capture_cpu", name, dtype)
        if name == "ffn_moe_topk-3":
            expert["topk_equal"] = bool(np.array_equal(ref, cpu))
            expert["topk_ref"] = ref.tolist()
            expert["topk_cpu"] = cpu.tolist()
        elif name == "ffn_moe_weights-3":
            expert["weights_max_abs"] = float(np.abs(ref - cpu).max())
        elif name == "ffn_moe_up-3":
            expert["up_rel_l2"] = rel_l2(ref, cpu)
            expert["up_max_abs"] = float(np.abs(ref - cpu).max())
        elif name == "ffn_moe_down-3":
            expert["down_rel_l2"] = rel_l2(ref, cpu)
            expert["down_max_abs"] = float(np.abs(ref - cpu).max())
            rr = ref.reshape(10, -1)
            cc = cpu.reshape(10, -1)
            per = [rel_l2(rr[i], cc[i]) for i in range(10)]
            expert["down_per_expert_rel_l2"] = per
            expert["down_max_expert_rel_l2"] = float(max(per))

    # A prefix-only run must reproduce the last-prompt logits bit for bit.
    prefix_equal = None
    if check_prefix:
        prefix = {
            "prompt": prompt,
            "prompt_tokens": prompt_tokens,
            "answer_tokens": [],
            "all_tokens": prompt_tokens,
            "n_vocab": tokens["n_vocab"],
        }
        (d / "tokens_prefix.json").write_text(json.dumps(prefix))
        run(
            [
                cpu_bin,
                "-m",
                model,
                "--tokens",
                d / "tokens_prefix.json",
                "--logits-from",
                str(target),
                "--logits-out",
                d / "logits_cpu_prefix.swiklog",
            ],
            logs,
            "cpu_prefix",
        )
        _, prefix_logits = read_swiklog1(d / "logits_cpu_prefix.swiklog")
        prefix_equal = bool(np.array_equal(prefix_logits[target], cpu_logits[target]))

    first_one_percent = next((i for i, v in enumerate(layer_rel) if v >= 0.01), None)
    first_two_percent = next((i for i, v in enumerate(layer_rel) if v >= 0.02), None)

    metrics = {
        "prompt_id": prompt_id,
        "prompt": prompt,
        "n_prompt_tokens": n_prompt,
        "n_answer_tokens": n_answer,
        "n_total_tokens": n_total,
        "answer_token_ids": answer_tokens,
        "target_position": target,
        "kl_b1_vs_b32": kl_b1_b32,
        "kl_b32_vs_b1": kl_b32_b1,
        "kl_cpu_vs_b1": kl_cpu_b1,
        "kl_cpu_vs_b32": kl_cpu_b32,
        "ratio_cpu_b1_over_self": kl_cpu_b1 / max(kl_b1_b32, 1e-30),
        "ratio_cpu_b32_over_self": kl_cpu_b32 / max(kl_b32_b1, 1e-30),
        "top1_agree_b1": top1_b1,
        "top1_agree_b32": top1_b32,
        "top1_agree_b1_b32": top1_b1_b32,
        "top1_true_b1": true_b1,
        "top1_true_b32": true_b32,
        "top1_true_cpu": true_cpu,
        "layer_rel_l2": layer_rel,
        "layer_max_abs": layer_max,
        "layer_self_noise_rel_l2": layer_self_rel,
        "layer_self_noise_max_abs": layer_self_max,
        "first_layer_rel_ge_1pct": first_one_percent,
        "first_layer_rel_ge_2pct": first_two_percent,
        "layer3_expert": expert,
        "prefix_logits_bitwise_equal": prefix_equal,
    }
    (d / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path(MODEL))
    exe = ".exe" if os.name == "nt" else ""
    ap.add_argument(
        "--ref-bin",
        type=Path,
        default=Path("benchmarks/nano_cpu/nano_ref" + exe),
    )
    ap.add_argument(
        "--cpu-bin",
        type=Path,
        default=Path("target/release/nano_cpu" + exe),
    )
    ap.add_argument("--out-dir", type=Path, default=Path("runs/nano_cpu/compare"))
    ap.add_argument("--no-prefix-check", action="store_true")
    ap.add_argument(
        "--reuse-ref",
        action="store_true",
        help="reuse existing reference outputs if present (only rerun CPU)",
    )
    ap.add_argument("--only", default="", help="comma-separated prompt ids")
    args = ap.parse_args()
    only = set(x for x in args.only.split(",") if x)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid, prompt in PROMPTS:
        if only and pid not in only:
            continue
        print(f"=== {pid} ===", flush=True)
        m = compare_prompt(
            pid,
            prompt,
            args.out_dir,
            args.ref_bin,
            args.cpu_bin,
            args.model,
            not args.no_prefix_check,
            args.reuse_ref,
        )
        rows.append(m)
        ex = m["layer3_expert"]
        print(
            f"n_prompt={m['n_prompt_tokens']} n_answer={m['n_answer_tokens']} "
            f"KL(cpu|b1)={m['kl_cpu_vs_b1']:.6f} self(b1|b32)={m['kl_b1_vs_b32']:.6f} "
            f"ratio={m['ratio_cpu_b1_over_self']:.3f} "
            f"ratio_b32={m['ratio_cpu_b32_over_self']:.3f} "
            f"top1={m['top1_agree_b1']}/{m['n_answer_tokens']} "
            f"top1_b32={m['top1_agree_b32']}/{m['n_answer_tokens']} "
            f"first>=1%={m['first_layer_rel_ge_1pct']} first>=2%={m['first_layer_rel_ge_2pct']} "
            f"topk3={ex['topk_equal']} prefix_equal={m['prefix_logits_bitwise_equal']}",
            flush=True,
        )
    if rows:
        summary = {
            "prompts": rows,
            "mean_kl_cpu_vs_b1": float(np.mean([r["kl_cpu_vs_b1"] for r in rows])),
            "mean_kl_b1_vs_b32": float(np.mean([r["kl_b1_vs_b32"] for r in rows])),
            "mean_ratio_b1": float(np.mean([r["ratio_cpu_b1_over_self"] for r in rows])),
            "mean_kl_cpu_vs_b32": float(np.mean([r["kl_cpu_vs_b32"] for r in rows])),
            "mean_ratio_b32": float(
                np.mean([r["ratio_cpu_b32_over_self"] for r in rows])
            ),
            "mean_layer_rel_l2": [
                float(np.mean([r["layer_rel_l2"][i] for r in rows])) for i in range(40)
            ],
            "mean_layer_self_noise_rel_l2": [
                float(np.mean([r["layer_self_noise_rel_l2"][i] for r in rows]))
                for i in range(40)
            ],
            "max_layer_rel_l2": [
                float(np.max([r["layer_rel_l2"][i] for r in rows])) for i in range(40)
            ],
            "top1_agree_b1_b32_total": int(sum(r["top1_agree_b1_b32"] for r in rows)),
            "top1_agree_b1_total": int(sum(r["top1_agree_b1"] for r in rows)),
            "top1_agree_b32_total": int(sum(r["top1_agree_b32"] for r in rows)),
            "top1_total": int(sum(r["n_answer_tokens"] for r in rows)),
        }
        (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: v for k, v in summary.items() if k != "prompts"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
