#!/usr/bin/env python3
"""Compare the optional MTP ideas of nano_run, one configuration at a time."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

AUTO = ["--mtp-auto"]
CONFIGS = {
    "auto": AUTO,
    "long-copy": AUTO + ["--mtp-long-copy", "31"],
    "batch-kv": AUTO + ["--mtp-batch-kv"],
    "copy-resume": AUTO + ["--mtp-copy-resume"],
    "extend": AUTO + ["--mtp-extend", "5"],
    "wide": AUTO + ["--mtp-wide", "7"],
    "prefetch": AUTO + ["--mtp-prefetch"],
    "promote": AUTO + ["--mtp-promote", "4"],
    "skip-miss": AUTO + ["--mtp-skip-miss", "0.03"],
    "accept-margin": AUTO + ["--mtp-accept-margin", "0.5"],
    "fast": AUTO + ["--mtp-fast"],
    "fast+lossy": AUTO
    + ["--mtp-fast", "--mtp-skip-miss", "0.03", "--mtp-accept-margin", "0.5"],
}

SOURCE = '''import json
import time


class TaskStore:
    """Tasks kept in memory and saved to one JSON file."""

    def __init__(self, path):
        self.path = path
        self.tasks = {}
        self.next_id = 1

    def load(self):
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        self.tasks = {int(key): value for key, value in data["tasks"].items()}
        self.next_id = data["next_id"]

    def save(self):
        data = {"tasks": self.tasks, "next_id": self.next_id}
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def add(self, title, priority=0):
        task = {"title": title, "priority": priority, "done": False, "created": time.time()}
        self.tasks[self.next_id] = task
        self.next_id += 1
        return self.next_id - 1

    def finish(self, task_id):
        self.tasks[task_id]["done"] = True

    def remove(self, task_id):
        del self.tasks[task_id]

    def open_tasks(self):
        rows = [(key, task) for key, task in self.tasks.items() if not task["done"]]
        return sorted(rows, key=lambda row: (-row[1]["priority"], row[1]["created"]))
'''

PROMPTS = {
    "code": "Write a Python module with an LRU cache class, a trie class and a "
    "priority queue class, each with docstrings and unit tests. Output only code.",
    "edit": "Rename `finish` to `complete`, make `load` do nothing when the file does "
    "not exist, and return the complete file. Output only code.\n\n```python\n"
    + SOURCE
    + "```",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--nano-run", default="target/release/nano_run")
    p.add_argument("--model", required=True)
    p.add_argument("--mtp-model", required=True)
    p.add_argument("--out-dir", type=Path, default=Path("runs/mtp_options"))
    p.add_argument("--n-gen", type=int, default=512)
    p.add_argument("--only", help="comma-separated configurations")
    p.add_argument("--prompts", default="code,edit", help="comma-separated prompt names")
    p.add_argument("extra", nargs="*", help="after --: arguments added to every run")
    args = p.parse_args()
    args.configs = args.only.split(",") if args.only else list(CONFIGS)
    args.prompts = args.prompts.split(",")
    for name, known in [(c, CONFIGS) for c in args.configs] + [(q, PROMPTS) for q in args.prompts]:
        if name not in known:
            p.error(f"unknown name {name}; use {', '.join(known)}")
    return args


def run(args, config, prompt):
    """Result of one run, or None when it failed.  A finished run is reused
    only if it was made with the same command."""
    out = args.out_dir / f"{prompt}-{config}"
    out.mkdir(parents=True, exist_ok=True)
    prompt_file = out / "prompt.txt"
    prompt_file.write_text(PROMPTS[prompt], encoding="utf-8")
    command = [args.nano_run, "generate", "--model", args.model]
    command += ["--mtp-model", args.mtp_model, "--prompt-file", str(prompt_file)]
    command += ["--n-gen", str(args.n_gen), "--out-dir", str(out)]
    command += CONFIGS[config] + args.extra
    result, stamp = out / "tokens.json", out / "command.json"
    if not (result.exists() and stamp.exists() and json.loads(stamp.read_text()) == command):
        stamp.unlink(missing_ok=True)
        result.unlink(missing_ok=True)
        print(f"running {prompt} / {config} ...", file=sys.stderr, flush=True)
        with open(out / "log.txt", "w", encoding="utf-8") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        if code != 0 or not result.exists():
            print(f"  failed ({code}), see {out / 'log.txt'}", file=sys.stderr)
            return None
        stamp.write_text(json.dumps(command))
    return json.loads(result.read_text(encoding="utf-8"))


def same_prefix(a, b):
    """Number of equal tokens at the start of two answers."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def main():
    args = parse_args()
    rows = []
    for prompt in args.prompts:
        base = None
        for config in args.configs:
            r = run(args, config, prompt)
            if r is None:
                rows.append((prompt, config, "failed", "", "", "", ""))
                continue
            base = base or r
            speed, base_speed = r["decode_tok_s"], base["decode_tok_s"]
            mtp = r.get("mtp") or {}
            rounds = mtp.get("rounds") or 0
            per_round = f"{mtp.get('emitted', 0) / rounds:.2f}" if rounds else "-"
            tokens, base_tokens = r["answer_tokens"], base["answer_tokens"]
            same = same_prefix(tokens, base_tokens)
            equal = "yes" if tokens == base_tokens else f"first {same}"
            gain = f"{100 * (speed / base_speed - 1):+.1f}%" if base_speed else "-"
            rows.append(
                (prompt, config, f"{speed:.2f}", gain, per_round, str(len(tokens)), equal)
            )
    head = ("prompt", "config", "tok/s", "vs first", "tokens/round", "tokens", "same answer")
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for row in rows:
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
