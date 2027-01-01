#!/usr/bin/env python3
"""How well the expert memory table would prefetch into VRAM.

Replays expert records (`expert_record`) and asks, for every answer token,
which experts the table of `src/expert_ahead.rs` would have copied before the
router ran.  See predict_hits.md.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass, field
from pathlib import Path

import record_io

MB = 1_000_000
# VRAM moves the engine makes after one token (`PROMO_BUDGET`).
PROMO_BUDGET = 24
# Routed experts of the IQ2_S file: 29,909,581,824 bytes in 28 x 512 experts.
IQ2_S_EXPERT_BYTES = 2_086_327


class Predictor:
    """`ExpertPredictor` of the engine: the token pair first, then the token."""

    def __init__(self, cap: int = 16_384):
        self.cap = cap
        self.pairs: dict = {}
        self.singles: dict = {}

    def _insert(self, table: dict, key, value) -> None:
        table[key] = value
        if len(table) > self.cap:
            del table[next(iter(table))]

    def learn(self, prev, token, experts) -> None:
        if prev is not None:
            self._insert(self.pairs, (prev, token), experts)
        self._insert(self.singles, token, experts)

    def predict(self, prev, token):
        found = self.pairs.get((prev, token))
        return self.singles.get(token) if found is None else found


def capacities(slots: int, n_layers: int) -> list[int]:
    base, extra = divmod(slots, n_layers)
    return [base + (layer < extra) for layer in range(n_layers)]


class Cache:
    """VRAM slots of every layer under the engine's `score` replacement.

    An approximation: every expert is assumed to have a copy in RAM, and the
    prompt is counted token by token before one refill.
    """

    def __init__(self, caps: list[int]):
        self.caps = caps
        self.slots: list[set] = [set() for _ in caps]
        self.fast: list[dict] = [{} for _ in caps]
        self.slow: list[dict] = [{} for _ in caps]
        self.last: list[dict] = [{} for _ in caps]
        self.clock = 0
        self.tokens = 0

    def resident(self, layer: int) -> set:
        return set(self.slots[layer])

    def _score(self, layer: int, expert: int) -> float:
        return self.fast[layer].get(expert, 0.0) + 0.5 * self.slow[layer].get(expert, 0.0)

    def count(self, layer: int, selected: list[int]) -> None:
        self.clock += 1
        for e in selected:
            self.fast[layer][e] = self.fast[layer].get(e, 0.0) + 1.0
            self.slow[layer][e] = self.slow[layer].get(e, 0.0) + 1.0
            self.last[layer][e] = self.clock

    def promote(self, layer: int, selected: list[int], budget: int) -> int:
        """Move missed experts into slots; call before counting the token."""
        slots, last = self.slots[layer], self.last[layer]
        used = set(selected)
        coldest = None
        moved = 0
        for e in selected:
            if moved >= budget:
                break
            if e in slots:
                continue
            if len(slots) >= self.caps[layer]:
                if coldest is None:
                    coldest = sorted(
                        (r for r in slots if r not in used),
                        key=lambda r: (self._score(layer, r), last.get(r, 0)),
                        reverse=True,
                    )
                if not coldest:
                    break
                worst = self._score(layer, coldest[-1])
                fast, slow = self.fast[layer].get(e, 0.0), self.slow[layer].get(e, 0.0)
                hot = fast + slow > 0.0
                if worst != 0.0 and not (hot and fast + 1.0 + 0.5 * (slow + 1.0) > worst):
                    continue
                slots.remove(coldest.pop())
            slots.add(e)
            moved += 1
        return moved

    def refill(self) -> None:
        """Load the highest scores, as the engine does after a prompt."""
        for layer, cap in enumerate(self.caps):
            last = self.last[layer]
            order = sorted(last, key=lambda e: (self._score(layer, e), last[e]), reverse=True)
            self.slots[layer] = set(order[:cap])

    def end_token(self) -> None:
        self.tokens += 1
        for every, counts in ((64, self.fast), (600, self.slow)):
            if self.tokens % every == 0:
                for layer in counts:
                    for e in layer:
                        layer[e] *= 0.5


@dataclass
class Timing:
    """One token takes `step_ms`, split evenly over the layers.  Layer `l`
    needs its experts at `(l + need_at)` layer times after the token starts."""

    step_ms: float
    pcie_gbs: float
    expert_bytes: int = IQ2_S_EXPERT_BYTES
    need_at: float = 0.5


def arrived(need_ms: float, ahead: int, count: int, expert_bytes: int, pcie_gbs: float) -> int:
    """Of `count` copies queued behind `ahead` others, those done by `need_ms`."""
    done = math.floor(need_ms * pcie_gbs * 1e6 / expert_bytes + 1e-9) - ahead
    return max(0, min(count, done))


@dataclass
class Stats:
    """Per layer sums over the answer tokens."""

    n_layers: int
    tokens: int = 0
    guessed_tokens: int = 0
    missed: list = field(default_factory=list)
    right: list = field(default_factory=list)
    wasted: list = field(default_factory=list)
    on_time: list = field(default_factory=list)
    # Tokens with copies queued for the layer, and those where all arrived.
    queued_tokens: list = field(default_factory=list)
    full_tokens: list = field(default_factory=list)

    def __post_init__(self):
        for name in ("missed", "right", "wasted", "on_time", "queued_tokens", "full_tokens"):
            if not getattr(self, name):
                setattr(self, name, [0] * self.n_layers)

    def add(self, other: "Stats") -> None:
        self.tokens += other.tokens
        self.guessed_tokens += other.guessed_tokens
        for name in ("missed", "right", "wasted", "on_time", "queued_tokens", "full_tokens"):
            setattr(self, name, [a + b for a, b in zip(getattr(self, name), getattr(other, name))])


def token_ids(meta: dict, n_prompt: int, n_generated: int) -> list:
    """Token id of every record row; None where the metadata has none."""
    generated = meta["generated_token_ids"]
    prompt = meta.get("prompt_token_ids", [None] * n_prompt)
    if len(prompt) != n_prompt or len(generated) != n_generated:
        raise ValueError(
            f"token ids {len(prompt)}+{len(generated)} do not match the record {n_prompt}+{n_generated}"
        )
    return list(prompt) + list(generated)


def evaluate(record: dict, ids: list, caps: list[int], timing: Timing | None = None) -> Stats:
    n_layers = record["n_layers"]
    predictor, cache, stats = Predictor(), Cache(caps), Stats(n_layers)
    prev = None
    for row, token in enumerate(ids):
        selected = record["experts"][row].tolist()
        answer = row >= record["n_prompt_tokens"]
        if row and row == record["n_prompt_tokens"]:
            cache.refill()
        if answer:
            stats.tokens += 1
            guess = None if token is None else predictor.predict(prev, token)
            stats.guessed_tokens += guess is not None
            queued, budget = 0, PROMO_BUDGET
            for layer in range(n_layers):
                resident = cache.resident(layer)
                missing = set(selected[layer]) - resident
                copies = set() if guess is None else set(guess[layer]) - resident
                right = len(copies & missing)
                stats.missed[layer] += len(missing)
                stats.right[layer] += right
                stats.wasted[layer] += len(copies) - right
                if timing and copies:
                    need = (layer + timing.need_at) * timing.step_ms / n_layers
                    done = arrived(need, queued, len(copies), timing.expert_bytes, timing.pcie_gbs)
                    # The order inside a layer is unknown, so the right copies
                    # get their share of the ones that arrived.
                    stats.on_time[layer] += right * done / len(copies)
                    stats.queued_tokens[layer] += 1
                    stats.full_tokens[layer] += done == len(copies)
                queued += len(copies)
                budget -= cache.promote(layer, selected[layer], budget)
        for layer in range(n_layers):
            cache.count(layer, selected[layer])
        cache.end_token()
        if token is not None:
            predictor.learn(prev, token, selected)
        prev = token
    return stats


def percent(part: float, whole: float) -> str:
    return f"{100.0 * part / whole:.1f}%" if whole else "-"


def report(paths: list[Path], slots: int, timing: Timing | None) -> str:
    total, layer_ids, with_prompt = None, None, 0
    selections = 0
    for path in paths:
        record = record_io.read_record(path)
        meta = record_io.load_meta(Path(path).with_suffix(".meta.json"))
        with_prompt += "prompt_token_ids" in meta
        ids = token_ids(meta, record["n_prompt_tokens"], record["n_generated_tokens"])
        if layer_ids is None:
            layer_ids = record["layer_ids"]
            total = Stats(record["n_layers"])
        elif layer_ids != record["layer_ids"]:
            raise ValueError(f"{path}: other layers than the first record")
        stats = evaluate(record, ids, capacities(slots, record["n_layers"]), timing)
        total.add(stats)
        selections += stats.tokens * record["n_layers"] * record["n_used"]
    if not total or not total.tokens:
        raise ValueError("the records hold no answer tokens")

    size = timing.expert_bytes if timing else IQ2_S_EXPERT_BYTES
    missed, right, wasted = sum(total.missed), sum(total.right), sum(total.wasted)
    per_token = lambda count: count * size / MB / total.tokens
    lines = [
        f"records {len(paths)} ({with_prompt} with prompt token ids), answer tokens {total.tokens}, "
        f"with a guess {percent(total.guessed_tokens, total.tokens)}",
        f"simulated VRAM hit rate {percent(selections - missed, selections)} at {slots} slots",
        f"missing experts guessed {percent(right, missed)}, copies that were used {percent(right, right + wasted)}",
        f"MB per token: missing {per_token(missed):.1f}, guessed {per_token(right):.1f}, wasted {per_token(wasted):.1f}",
    ]
    if timing:
        lines.append(
            f"missing experts guessed and in time {percent(sum(total.on_time), missed)} "
            f"(step {timing.step_ms} ms, PCIe {timing.pcie_gbs} GB/s, need at {timing.need_at})"
        )
    lines.append("")
    header = "layer  missing/token  guessed  wasted MB/token"
    lines.append(header + ("  in time  all copies done" if timing else ""))
    for i, layer in enumerate(layer_ids):
        line = (
            f"{layer:5d}  {total.missed[i] / total.tokens:13.2f}  "
            f"{percent(total.right[i], total.missed[i]):>7}  {per_token(total.wasted[i]):15.2f}"
        )
        if timing:
            line += (
                f"  {percent(total.on_time[i], total.missed[i]):>7}"
                f"  {percent(total.full_tokens[i], total.queued_tokens[i]):>15}"
            )
        lines.append(line)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("records", nargs="+", type=Path, help="NAME.bin with NAME.meta.json beside it")
    ap.add_argument("--slots", type=int, default=5767, help="VRAM expert slots (default 5767)")
    ap.add_argument("--step-ms", type=float, help="time of one decoded token")
    ap.add_argument("--pcie-gbs", type=float, help="RAM to VRAM copy speed")
    ap.add_argument("--expert-bytes", type=int, default=IQ2_S_EXPERT_BYTES)
    ap.add_argument("--need-at", type=float, default=0.5,
                    help="how far into its own time a layer needs its experts (0..1)")
    args = ap.parse_args()
    if (args.step_ms is None) != (args.pcie_gbs is None):
        ap.error("give both --step-ms and --pcie-gbs, or neither")
    timing = None
    if args.step_ms is not None:
        timing = Timing(args.step_ms, args.pcie_gbs, args.expert_bytes, args.need_at)
    print(report(args.records, args.slots, timing))


if __name__ == "__main__":
    main()
