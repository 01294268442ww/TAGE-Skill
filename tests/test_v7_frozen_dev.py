"""Synthetic-only tests for a frozen evaluation after independent training."""
from __future__ import annotations

import json
import sys
import unittest
from unittest.mock import patch

import appworld_c8 as c8
import run_v7_appworld as aw
import run_v7_frozen_dev as frozen
import test_v7_train_dev as fixtures


def episode(tid, pos, retrieval, *args):
    row, steps = fixtures.simulated_episode(tid, pos, retrieval, *args)
    event = dict(step=1, action_type="execute", code="print(1)", invalid=False, task_completed=False)
    row.update(memory_injected=bool(retrieval.formatted_memory), actor_input_tokens=15,
               actor_output_tokens=5, action_events=[event, dict(event, step=2)])
    return row, steps


class FrozenDevTest(unittest.TestCase):
    setUp = fixtures.TrainDevTest.setUp
    train = fixtures.TrainDevTest.invoke

    def evaluate(self, worker):
        args = ["run_v7_frozen_dev.py", "--worker", worker, "--run-tag", "case",
                "--split", "dev", "--model", "synthetic", "--transport", "mock",
                "--c8-diff-threshold", str(c8.C8_WORKERS[worker])]
        with patch.object(sys, "argv", args), patch.object(aw.TageLedger, "update_episode", side_effect=AssertionError), \
             patch.object(aw.AppWorldOnlineFlatStore, "ingest", side_effect=AssertionError), \
             patch.object(aw.TageScorer, "evaluate_episode_disagreements", side_effect=AssertionError):
            frozen.main()

    def test_frozen_grid_repeated_eval_and_resume(self):
        with patch.object(aw, "_run_aw_episode", side_effect=episode):
            for w in c8.C8_WORKERS:
                folder = self.train(w, stop=7)
                ck = c8.state_hash(folder / "train")
                if w == fixtures.WK:
                    (folder / "dev").mkdir()
                    reserved = dict(worker=w, dev_policy="frozen",
                                    train_config_sha256=frozen.digest(folder / "run_config.json"))
                    (folder / "dev/handoff.json").write_text(json.dumps(reserved))
                    with self.assertRaisesRegex(ValueError, "does not belong"):
                        self.train(w)
                    self.assertFalse((folder / "dev" / (w + "__r1.jsonl")).exists())
                self.evaluate(w)
                log = folder / "frozen_dev" / (w + "__r1.jsonl")
                original = log.read_bytes()
                self.evaluate(w)
                self.assertEqual(log.read_bytes(), original)
                log.write_bytes(original.splitlines(keepends=True)[0])
                self.evaluate(w)
                self.assertEqual(log.read_bytes(), original)
                self.assertEqual(ck, c8.state_hash(folder / "train"))
                self.assertFalse((folder / "frozen_dev/tage_ledger.json").exists())
                self.assertFalse((folder / "frozen_dev/flat_store").exists())
                rows = aw.load_existing_rows(log)
                self.assertEqual([r["task_idx"] for r in rows], [7, 8, 9])
                self.assertTrue(all(r["memory_injected"] and r["retrieved_ids"] for r in rows))
                self.assertTrue(all(r["train_state_sha256"] == ck and not r["tage_anchor_added"] for r in rows))
        result = frozen.collect(self.root / "case")
        self.assertEqual([a["dev_calls"] for a in result["arms"]], [6]*4)
        self.assertEqual([a["tgc_hits"] for a in result["arms"]], [1]*4)
        self.assertEqual([a["dev_updates"] for a in result["arms"]], [0]*4)

    def test_partial_and_corrupt_training_are_rejected(self):
        with patch.object(aw, "_run_aw_episode", side_effect=episode):
            w = fixtures.WK
            folder = self.train(w, stop=4)
            with self.assertRaisesRegex(ValueError, "incomplete train"):
                self.evaluate(w)
            self.train(w, stop=7)
            p = folder / "train/tage_ledger.json"
            p.write_text(p.read_text() + " ")
            with self.assertRaisesRegex(ValueError, "committed row"):
                self.evaluate(w)
            self.assertFalse((folder / "frozen_dev").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
