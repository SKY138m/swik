#!/usr/bin/env python3
"""Run the 20-question quality/recording suite with expert_record.

The script never prints model output.  Raw answers stay in the metadata JSON
files; the grader only reads the `final_answer` and `thinking` fields.

While the model process is alive the script polls the amdgpu sysfs VRAM
counters and records the minimum free VRAM.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TOOL = HERE / ("expert_record.exe" if os.name == "nt" else "expert_record")
QUESTIONS = HERE / "questions.json"
TOOLS = HERE / "tools.json"
RECORDS = HERE / "records"
RUNS = HERE / "runs"

MODELS = {
    "iq2s": {
        "path": os.environ.get(
            "SWIK_NANO_IQ2S",
            str(ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_S.gguf"),
        ),
        "sha256": "b069ce9b8cccaf8d7fd03c632e9558d175b5d6b530da5990813cab950755816d",
        "ncmoe": 29,
    },
    "iq3s": {
        "path": os.environ.get(
            "SWIK_NANO_IQ3S",
            str(ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ3_S.gguf"),
        ),
        "sha256": "39f1a2f2c07d827973a198e65a7ede995d5e137cf6562e0012c11c0c21276409",
        "ncmoe": 31,
    },
}


def load_questions() -> list[dict]:
    return json.loads(QUESTIONS.read_text(encoding="utf-8"))["questions"]


def vram_total_bytes() -> int:
    if sys.platform != "linux":
        raise RuntimeError("amdgpu sysfs VRAM counters are Linux-only")
    for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"):
        return int(p.read_text().strip())
    raise RuntimeError("cannot find amdgpu VRAM counters")


def vram_free_bytes() -> int:
    if sys.platform != "linux":
        raise RuntimeError("amdgpu sysfs VRAM counters are Linux-only")
    for p in Path("/sys/class/drm").glob("card*/device/mem_info_vram_total"):
        total = int(p.read_text().strip())
        used = int(Path(str(p).replace("total", "used")).read_text().strip())
        return total - used
    raise RuntimeError("cannot find amdgpu VRAM counters")


class VramMonitor(threading.Thread):
    def __init__(self, proc: subprocess.Popen, min_free_bytes: int):
        super().__init__(daemon=True)
        self.proc = proc
        self.min_free_bytes = min_free_bytes
        self.min_free = None
        self.started = False
        self.low_vram = False
        self.kill_free = None
        self.stop = threading.Event()

    def run(self) -> None:
        if sys.platform != "linux":
            return
        while not self.stop.is_set() and self.proc.poll() is None:
            try:
                comm = Path(f"/proc/{self.proc.pid}/comm").read_text().strip()
            except OSError:
                comm = ""
            if comm == TOOL.name:
                self.started = True
                free = vram_free_bytes()
                if self.min_free is None or free < self.min_free:
                    self.min_free = free
                if free < self.min_free_bytes:
                    self.low_vram = True
                    self.kill_free = free
                    self.proc.kill()
                    self.stop.set()
            time.sleep(0.1)


def run_one(
    q: dict,
    model_key: str,
    seed: int,
    meta_path: Path,
    bin_path: Path | None,
    max_tokens: int,
    ctx: int,
    threads: int,
    timeout: int,
    min_free_mb: int,
    ncmoe: int | None,
    force: bool,
) -> bool:
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    if bin_path is not None:
        bin_path.parent.mkdir(parents=True, exist_ok=True)
    if meta_path.exists() and not force:
        if bin_path is None or bin_path.exists():
            print(f"skip {meta_path}", flush=True)
            return True
    model = MODELS[model_key]
    cmd = [
        str(TOOL),
        "-m",
        model["path"],
        "-ngl",
        "99",
        "-ncmoe",
        str(ncmoe if ncmoe is not None else model["ncmoe"]),
        "-c",
        str(ctx),
        "-n",
        str(max_tokens),
        "-t",
        str(threads),
        "--temp",
        "1.0",
        "--top-p",
        "1.0",
        "--min-p",
        "0.005",
        "--top-k",
        "0",
        "--seed",
        str(seed),
        "--log-disable",
        "-p",
        q["prompt"],
        "--out-meta",
        str(meta_path),
    ]
    if bin_path is not None:
        cmd += ["--out-bin", str(bin_path)]
    if q.get("tools"):
        cmd += ["--tools-file", str(TOOLS)]

    print(f"run {model_key} {q['id']} seed={seed}", flush=True)
    for attempt in range(1, 6):
        t0 = time.time()
        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        monitor = VramMonitor(proc, min_free_mb * 1024 * 1024)
        monitor.start()
        timed_out = False
        try:
            _, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            _, stderr = proc.communicate()
            timed_out = True
        monitor.stop.set()
        monitor.join(timeout=1)
        elapsed = time.time() - t0
        if proc.returncode != 0 or timed_out:
            print(
                f"FAILED {q['id']} seed={seed} rc={proc.returncode} timeout={timed_out} "
                f"low_vram={monitor.low_vram} min_free={monitor.min_free} "
                f"threshold={min_free_mb * 1024 * 1024}\n"
                f"{stderr[-2000:]}",
                file=sys.stderr,
                flush=True,
            )
            return False
        min_free_mb = None if monitor.min_free is None else monitor.min_free / (1024 * 1024)
        break
    else:
        return False

    # Keep the run metadata small and add the measured run facts.
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["run"] = {
        "elapsed_sec": round(elapsed, 2),
        "vram_min_free_mb": None if min_free_mb is None else round(min_free_mb, 1),
        "vram_total_mb": (
            None
            if sys.platform != "linux"
            else round(vram_total_bytes() / (1024 * 1024), 1)
        ),
        "model_key": model_key,
        "seed": seed,
        "ncmoe": ncmoe if ncmoe is not None else model["ncmoe"],
        "max_tokens": max_tokens,
        "n_ctx": ctx,
        "threads": threads,
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(
        f"ok {model_key} {q['id']} seed={seed} elapsed={elapsed:.1f}s "
        f"generated={meta.get('n_generated_tokens')} "
        f"thinking={meta.get('thinking_tokens')} final={meta.get('final_tokens')} "
        f"stop={meta.get('stop_reason')} min_free_mb={min_free_mb}",
        flush=True,
    )
    return True


def quality_meta(model_key: str, qid: str, seed: int) -> Path:
    return RUNS / model_key / f"{qid}-s{seed}.meta.json"


def action_record(
    args: argparse.Namespace, questions: list[dict], seeds: list[int]
) -> int:
    rc = 0
    for q in questions:
        ok = run_one(
            q,
            "iq2s",
            1,
            quality_meta("iq2s", q["id"], 1),
            RECORDS / f"{q['id']}.bin",
            args.max_tokens,
            args.ctx,
            args.threads,
            args.timeout,
            args.min_free_mb,
            None,
            args.force,
        )
        if ok:
            shutil.copyfile(quality_meta("iq2s", q["id"], 1), RECORDS / f"{q['id']}.meta.json")
        rc |= 0 if ok else 1
    return rc


def action_quality(
    args: argparse.Namespace, questions: list[dict], seeds: list[int]
) -> int:
    rc = 0
    for model_key in args.models.split(","):
        model_key = model_key.strip()
        if model_key not in MODELS:
            raise SystemExit(f"unknown model key: {model_key}")
        for q in questions:
            for seed in seeds:
                if model_key == "iq2s" and seed == 1:
                    # seed 1 of IQ2_S is the recorded conversation; reuse it.
                    meta_path = quality_meta("iq2s", q["id"], seed)
                    bin_path = RECORDS / f"{q['id']}.bin"
                    if meta_path.exists() and bin_path.exists():
                        print(f"skip {meta_path}", flush=True)
                        continue
                ok = run_one(
                    q,
                    model_key,
                    seed,
                    quality_meta(model_key, q["id"], seed),
                    None,
                    args.max_tokens,
                    args.ctx,
                    args.threads,
                    args.timeout,
                    args.min_free_mb,
                    None,
                    args.force,
                )
                rc |= 0 if ok else 1
    return rc


def action_repeat(args: argparse.Namespace, questions: list[dict], seeds: list[int]) -> int:
    qid = args.repeat_qid
    q = next(x for x in questions if x["id"] == qid)
    tmp_bin = Path(tempfile.gettempdir()) / f"swik_repeat_{qid}.bin"
    tmp_meta = Path(tempfile.gettempdir()) / f"swik_repeat_{qid}.meta.json"
    ok = run_one(
        q,
        "iq2s",
        1,
        tmp_meta,
        tmp_bin,
        args.max_tokens,
        args.ctx,
        args.threads,
        args.timeout,
        args.min_free_mb,
        None,
        True,
    )
    if not ok:
        return 1
    orig_bin = RECORDS / f"{qid}.bin"
    orig_meta = RUNS / "iq2s" / f"{qid}-s1.meta.json"
    a = json.loads(orig_meta.read_text(encoding="utf-8"))
    b = json.loads(tmp_meta.read_text(encoding="utf-8"))
    same_tokens = a.get("generated_token_ids") == b.get("generated_token_ids")
    same_bin = orig_bin.read_bytes() == tmp_bin.read_bytes()
    out = {
        "question": qid,
        "seed": 1,
        "same_generated_token_ids": same_tokens,
        "same_record_bin": same_bin,
        "orig_generated": a.get("n_generated_tokens"),
        "repeat_generated": b.get("n_generated_tokens"),
    }
    (HERE / "repeat_check.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(json.dumps(out, ensure_ascii=False), flush=True)
    return 0 if (same_tokens and same_bin) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["record", "quality", "repeat"])
    ap.add_argument("--models", default="iq2s,iq3s")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qids", default="")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--ctx", type=int, default=6144)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--min-free-mb", type=int, default=2048)
    ap.add_argument("--repeat-qid", default="ko-05")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    questions = load_questions()
    if args.qids:
        wanted = set(args.qids.split(","))
        questions = [q for q in questions if q["id"] in wanted]
    if args.limit:
        questions = questions[: args.limit]
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.action == "record":
        return action_record(args, questions, seeds)
    if args.action == "quality":
        return action_quality(args, questions, seeds)
    return action_repeat(args, questions, seeds)


if __name__ == "__main__":
    raise SystemExit(main())
