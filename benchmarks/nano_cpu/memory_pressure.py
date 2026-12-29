#!/usr/bin/env python3
"""Run a Nano engine while another process holds RAM or VRAM.

The engine is started first.  After --hog-delay seconds the helper allocates
R --gib (or VRAM --gib) and keeps it for --seconds; the engine continues for
--after seconds after the hog exits.  Samples and progress lines are written
to --out-dir.

Example:
  python3 benchmarks/nano_cpu/memory_pressure.py \
    --mode ram --hog-gib 10 --seconds 600 --out-dir /tmp/mem-ram \
    -- generate --model MODEL --prompt-file PROMPT \
    --n-gen 100000 --ctx 65536 --ignore-eos --expert-slots 5500 \
    --ram-experts-gib 16 --pinned-ram --progress-seconds 30
"""

import argparse
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

PROGRESS_RE = re.compile(
    r"\[progress\] generated=(\d+) decode_steps=(\d+) elapsed=([0-9.]+)s "
    r"decode_tok_s=([0-9.]+) free_vram=([0-9.]+) GiB"
)


def meminfo():
    values = {}
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2 and parts[0].endswith(":"):
                values[parts[0][:-1]] = int(parts[1])
    return {
        "available_mib": values.get("MemAvailable", 0) / 1024.0,
        "swap_used_mib": (values.get("SwapTotal", 0) - values.get("SwapFree", 0)) / 1024.0,
    }


def vmstat():
    values = {}
    with open("/proc/vmstat", encoding="ascii") as f:
        for line in f:
            parts = line.split()
            if len(parts) == 2 and parts[0] in ("pswpout", "pswpin"):
                values[parts[0]] = int(parts[1])
    return values


def vram():
    best = None
    for path in sorted(Path("/sys/class/drm").glob("card*/device/mem_info_vram_total")):
        try:
            total = int(path.read_text().strip())
            used = int((path.parent / "mem_info_vram_used").read_text().strip())
        except (OSError, ValueError):
            continue
        candidate = (total, total - used)
        if best is None or candidate[0] > best[0]:
            best = candidate
    if best is None:
        return {"vram_total_gib": None, "vram_free_gib": None}
    return {
        "vram_total_gib": best[0] / (1024.0**3),
        "vram_free_gib": best[1] / (1024.0**3),
    }


def sample():
    row = {"t": time.time()}
    row.update(meminfo())
    row.update(vram())
    row.update(vmstat())
    return row


def phase_stats(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None]
    if not values:
        return None
    return {
        "min": min(values),
        "max": max(values),
        "mean": sum(values) / len(values),
        "count": len(values),
    }


def main():
    argv = sys.argv[1:]
    if "--" not in argv:
        raise SystemExit("put engine arguments after --")
    split = argv.index("--")
    own, engine_args = argv[:split], argv[split + 1 :]
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("ram", "vram"), required=True)
    parser.add_argument("--hog-gib", type=float, required=True)
    parser.add_argument("--engine", default="./target/release/nano_run")
    parser.add_argument("--hog", default="./target/release/nano_mem_hog")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seconds", type=float, default=600.0)
    parser.add_argument("--hog-delay", type=float, default=25.0)
    parser.add_argument("--after", type=float, default=60.0)
    parser.add_argument("--sample-seconds", type=float, default=5.0)
    args = parser.parse_args(own)
    if not engine_args:
        raise SystemExit("engine arguments are empty")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    engine_log = out / "engine.log"
    hog_log = out / "hog.log"
    engine = None
    hog = None
    rows = []
    progress = []
    errors = []
    stop_reason = "completed"
    engine_offset = 0
    phase = "before"
    try:
        with open(engine_log, "w") as engine_out:
            engine = subprocess.Popen(
                [args.engine, *engine_args],
                stdout=engine_out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
        started = time.time()
        print(f"engine pid={engine.pid} phase=before", flush=True)
        next_sample = started
        hog_exit_at = None
        hog_start = started + args.hog_delay
        while True:
            now = time.time()
            if engine.poll() is not None:
                errors.append(f"engine exited early with {engine.returncode}")
                stop_reason = "engine_exit"
                break
            if hog is None and now >= hog_start:
                with open(hog_log, "w") as hog_out:
                    hog = subprocess.Popen(
                        [
                            args.hog,
                            args.mode,
                            "--gib",
                            str(args.hog_gib),
                            "--seconds",
                            str(int(args.seconds)),
                        ],
                        stdout=hog_out,
                        stderr=subprocess.STDOUT,
                        stdin=subprocess.DEVNULL,
                    )
                phase = "during"
                print(
                    f"hog pid={hog.pid} mode={args.mode} gib={args.hog_gib} phase=during",
                    flush=True,
                )
            if hog is not None and hog.poll() is not None and hog_exit_at is None:
                hog_exit_at = now
                phase = "after"
                print(f"hog exited code={hog.returncode} phase=after", flush=True)
            if hog_exit_at is not None and now >= hog_exit_at + args.after:
                stop_reason = "after_window_done"
                break
            if now >= next_sample:
                row = sample()
                row["phase"] = phase
                row["engine_elapsed"] = now - started
                rows.append(row)
                next_sample = now + args.sample_seconds
            try:
                with open(engine_log, "r", errors="replace") as f:
                    f.seek(engine_offset)
                    chunk = f.read()
                    engine_offset = f.tell()
                for line in chunk.splitlines():
                    match = PROGRESS_RE.search(line)
                    if match:
                        progress.append(
                            {
                                "phase": phase,
                                "engine_elapsed": time.time() - started,
                                "generated": int(match.group(1)),
                                "decode_steps": int(match.group(2)),
                                "decode_tok_s": float(match.group(4)),
                                "free_vram_gib": float(match.group(5)),
                            }
                        )
                if "Error:" in chunk or "panicked at" in chunk:
                    errors.append("error text in engine log")
            except OSError:
                pass
            time.sleep(min(0.5, max(0.05, next_sample - time.time())))
    finally:
        if engine is not None and engine.poll() is None:
            engine.send_signal(signal.SIGTERM)
            try:
                engine.wait(timeout=10)
            except subprocess.TimeoutExpired:
                engine.kill()
                engine.wait()
        if hog is not None and hog.poll() is None:
            hog.terminate()
            try:
                hog.wait(timeout=10)
            except subprocess.TimeoutExpired:
                hog.kill()
                hog.wait()

    summary = {
        "mode": args.mode,
        "hog_gib": args.hog_gib,
        "seconds": args.seconds,
        "hog_delay": args.hog_delay,
        "after": args.after,
        "stop_reason": stop_reason,
        "errors": errors,
        "engine_returncode": engine.returncode if engine else None,
        "hog_returncode": hog.returncode if hog else None,
        "progress": progress,
        "phases": {},
    }
    for name in ("before", "during", "after"):
        subset = [r for r in rows if r["phase"] == name]
        summary["phases"][name] = {
            "samples": len(subset),
            "available_mib": phase_stats(subset, "available_mib"),
            "swap_used_mib": phase_stats(subset, "swap_used_mib"),
            "vram_free_gib": phase_stats(subset, "vram_free_gib"),
        }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (out / "samples.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
