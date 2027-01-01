#!/usr/bin/env python3
"""Tests for predict_hits.py: python3 benchmarks/expert_usage/test_predict_hits.py"""

import json
import struct
import tempfile
import unittest
from pathlib import Path

import predict_hits as ph


def write_record(path: Path, n_prompt: int, rows: list[list[list[int]]], n_experts: int = 16) -> None:
    """rows[token][layer] is the list of expert ids."""
    n_layers, n_used = len(rows[0]), len(rows[0][0])
    head = struct.pack(
        "<8s7I", b"SWIKEXP1", 1, n_layers, n_experts, n_used,
        n_prompt, len(rows) - n_prompt, len(rows),
    )
    ids = struct.pack(f"<{n_layers}i", *range(n_layers))
    flat = [e for token in rows for layer in token for e in layer]
    path.write_bytes(head + ids + struct.pack(f"<{len(flat)}H", *flat))


class PredictorTest(unittest.TestCase):
    def test_pair_first_then_token_alone_then_nothing(self):
        p = ph.Predictor()
        p.learn(1, 5, "after 1")
        p.learn(2, 5, "after 2")
        self.assertEqual(p.predict(1, 5), "after 1")
        self.assertEqual(p.predict(9, 5), "after 2")
        self.assertIsNone(p.predict(1, 6))

    def test_forgets_the_oldest_token(self):
        p = ph.Predictor(cap=2)
        for token in (5, 6, 7):
            p.learn(None, token, token)
        self.assertIsNone(p.predict(None, 5))
        self.assertEqual(p.predict(None, 7), 7)


def use(cache, selected, budget=24):
    """One decoded token on layer 0: move first, count after, as the engine does."""
    moved = cache.promote(0, selected, budget)
    cache.count(0, selected)
    return moved


class CacheTest(unittest.TestCase):
    def test_slots_are_split_like_the_engine_splits_them(self):
        self.assertEqual(ph.capacities(5767, 28), [206] * 27 + [205])

    def test_a_miss_fills_a_free_slot(self):
        c = ph.Cache([2])
        use(c, [3, 4])
        self.assertEqual(c.resident(0), {3, 4})

    def test_a_newcomer_replaces_only_a_less_used_resident(self):
        c = ph.Cache([2])
        for _ in range(5):
            use(c, [1])
        use(c, [2])
        # Never used before: not worth a slot yet.
        use(c, [3])
        self.assertEqual(c.resident(0), {1, 2})
        # Second time it would reach 3.0, more than the 1.5 of expert 2.
        use(c, [3])
        self.assertEqual(c.resident(0), {1, 3})
        # 4 would reach 3.0, less than the 7.5 of expert 1, and 3 is selected.
        use(c, [3, 4])
        use(c, [3, 4])
        self.assertEqual(c.resident(0), {1, 3})

    def test_moves_stop_at_the_budget_of_the_token(self):
        c = ph.Cache([4])
        self.assertEqual(use(c, [1, 2, 3], budget=2), 2)
        self.assertEqual(c.resident(0), {1, 2})

    def test_after_the_prompt_the_most_used_experts_are_loaded(self):
        c = ph.Cache([2])
        for selected in ([1], [2], [2], [3], [3]):
            c.count(0, selected)
        c.refill()
        self.assertEqual(c.resident(0), {2, 3})


class ArrivalTest(unittest.TestCase):
    def test_counts_the_copies_that_fit_before_the_need(self):
        # 10 GB/s moves 10 MB in 1 ms: 5 copies of 2 MB, 2 of them queued ahead.
        self.assertEqual(ph.arrived(1.0, 2, 8, 2_000_000, 10.0), 3)
        self.assertEqual(ph.arrived(0.1, 2, 8, 2_000_000, 10.0), 0)
        self.assertEqual(ph.arrived(9.0, 2, 8, 2_000_000, 10.0), 8)


class EvaluateTest(unittest.TestCase):
    # Two tokens alternate, each with its own experts, and one slot per layer
    # holds only the experts of one of them.
    A = [[0], [1]]
    B = [[2], [3]]

    def record(self, directory: str, n_prompt: int):
        path = Path(directory) / "r.bin"
        rows = [self.A, self.B] * 3
        write_record(path, n_prompt, rows)
        return ph.record_io.read_record(path)

    def test_counts_the_missing_experts_that_were_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            rec = self.record(d, n_prompt=2)
            s = ph.evaluate(rec, [10, 11] * 3, [1, 1])
        self.assertEqual(s.tokens, 4)
        # B is loaded after the prompt.  A misses once and takes the slot, then
        # B misses twice: one expert in each layer each time.
        self.assertEqual(sum(s.missed), 6)
        self.assertEqual(sum(s.right), 6)
        self.assertEqual(sum(s.wasted), 0)

    def test_a_wrong_guess_is_a_wasted_copy(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "r.bin"
            # Token 11 uses B in the prompt and C in the answer.
            write_record(path, 2, [self.A, self.B, self.A, [[4], [5]]])
            s = ph.evaluate(ph.record_io.read_record(path), [10, 11, 10, 11], [1, 1])
        self.assertEqual(sum(s.missed), 4)
        self.assertEqual(sum(s.right), 2)
        self.assertEqual(sum(s.wasted), 2)

    def test_tokens_without_ids_are_neither_learned_nor_guessed(self):
        with tempfile.TemporaryDirectory() as d:
            rec = self.record(d, n_prompt=2)
            s = ph.evaluate(rec, [None, None, 10, 11, 10, 11], [1, 1])
        self.assertEqual(s.guessed_tokens, 2)
        self.assertEqual(sum(s.missed), 6)
        self.assertEqual(sum(s.right), 2)

    def test_a_slow_bus_leaves_the_first_layer_late(self):
        with tempfile.TemporaryDirectory() as d:
            rec = self.record(d, n_prompt=2)
            # Layer 0 needs its copy after 1 ms, layer 1 after 3 ms; 2 MB at
            # 1 GB/s takes 2 ms.
            timing = ph.Timing(step_ms=4.0, pcie_gbs=1.0, expert_bytes=2_000_000, need_at=0.5)
            s = ph.evaluate(rec, [10, 11] * 3, [1, 1], timing)
        self.assertEqual(s.on_time, [0.0, 0.0])
        with tempfile.TemporaryDirectory() as d:
            rec = self.record(d, n_prompt=2)
            timing = ph.Timing(step_ms=4.0, pcie_gbs=2.0, expert_bytes=2_000_000, need_at=0.5)
            s = ph.evaluate(rec, [10, 11] * 3, [1, 1], timing)
        self.assertEqual(s.on_time, [3.0, 3.0])


class TokenIdsTest(unittest.TestCase):
    def test_prompt_ids_are_used_when_the_record_has_them(self):
        meta = {"generated_token_ids": [7, 8]}
        self.assertEqual(ph.token_ids(meta, 2, 2), [None, None, 7, 8])
        meta["prompt_token_ids"] = [5, 6]
        self.assertEqual(ph.token_ids(meta, 2, 2), [5, 6, 7, 8])

    def test_ids_that_do_not_match_the_record_are_refused(self):
        with self.assertRaises(ValueError):
            ph.token_ids({"generated_token_ids": [7]}, 2, 2)


class CommandTest(unittest.TestCase):
    def test_reads_records_with_their_metadata_and_prints_totals(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "r.bin"
            write_record(path, 2, [[[0], [1]], [[2], [3]]] * 3)
            meta = {"generated_token_ids": [10, 11] * 2, "prompt_token_ids": [10, 11]}
            path.with_suffix(".meta.json").write_text(json.dumps(meta))
            out = ph.report([path], slots=2, timing=None)
        self.assertIn("answer tokens 4", out)
        self.assertIn("missing experts guessed 100.0%", out)


if __name__ == "__main__":
    unittest.main()
