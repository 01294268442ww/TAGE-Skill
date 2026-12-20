#!/usr/bin/env python3
"""C8 regression tests. Run in the AppWorld Python environment, no network."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tage_core import TageLedger, TageScorer
from run_v7_appworld import _check_run_config
from appworld_c8 import threshold


class C8Test(unittest.TestCase):
    q = np.array([1., 0.], dtype=np.float32)

    def advance(self, ledger, i, d, n, **extra):
        return ledger.update_episode(["item"], {"item": .75}, float(i % 2), self.q, ep_idx=i,
                                     n_diff_steps=d, n_probed_steps=int(d > 0), n_steps=n, **extra)

    def test_boundary_and_cold_start(self):
        for tau in [0., .3, .4, 1.]:
            ledger = TageLedger(c8_diff_threshold=tau)
            for i in range(5):
                result = self.advance(ledger, i, 10, 10)
                self.assertTrue(result["anchor_added"])
                if i == 0:
                    self.assertEqual(result["r_ref"], .5)
            for d in range(11):
                before = ledger.estimate_r_ref(self.q)
                result = self.advance(ledger, d+5, d, 10)
                self.assertEqual(result["r_ref"], before)
                self.assertEqual(result["c8_diff_rate"], d/10)
                self.assertEqual(result["anchor_added"], d <= int(tau*10))

    def test_legacy_and_all_anchor_equivalence(self):
        for tau in [0., 1.]:
            old = TageLedger()
            new = TageLedger(c8_diff_threshold=tau)
            for i in range(25):
                d = i % 6
                before = self.advance(old, i, d, None, disable_c8_anchor=(tau == 1.))
                after = self.advance(new, i, d, 5)
                for k in ("r_ref", "anchor_added", "updates", "quarantined_id"):
                    self.assertEqual(before[k], after[k])
            self.assertEqual(old.anchor_rewards, new.anchor_rewards)
            self.assertEqual(old.entries, new.entries)
            self.assertEqual(old.quarantine_log, new.quarantine_log)

    def test_invalid_input_is_rejected_before_mutation(self):
        for value in [-.1, 1.01, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                TageLedger(c8_diff_threshold=value)
            with self.assertRaises(ValueError):
                threshold(str(value))
        ledger = TageLedger(c8_diff_threshold=.3)
        for d, n in [(0, None), (5, 4), (-1, 2), (0, 0)]:
            with self.assertRaises(ValueError):
                self.advance(ledger, 0, d, n)
        self.assertEqual(ledger.episode_count, 0)
        self.assertFalse(ledger.entries)

    def test_persistence_and_mixed_resume_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "tage_ledger.json"
            ledger = TageLedger(c8_diff_threshold=.3)
            self.advance(ledger, 5, 3, 10)
            ledger.save(path)
            loaded = TageLedger.load(path)
            self.assertEqual(loaded.c8_diff_threshold, .3)
            self.assertEqual(loaded.anchor_rewards, [1.])
            raw = json.loads(path.read_text())
            del raw["params"]["c8_diff_threshold"]
            path.write_text(json.dumps(raw))
            self.assertEqual(TageLedger.load(path).c8_diff_threshold, 0.)
            cfg = {"c8_diff_threshold": .3, "max_tokens": 1024}
            _check_run_config(path.parent, cfg, False)
            _check_run_config(path.parent, cfg, True)
            for changes in ({"c8_diff_threshold": .4}, {"max_tokens": 512}):
                with self.assertRaisesRegex(RuntimeError, "mismatch"):
                    _check_run_config(path.parent, {**cfg, **changes}, True)

    def test_logprob_failure_is_distinct_from_low_margin(self):
        scorer = TageScorer(None, "mock", mode="logprob")
        scorer.resolved_mode = "vllm_prompt_logprobs"
        for score, reason in [(None, "missing_logprob"), (-1., "low_margin")]:
            with patch.object(scorer, "_call_raw_batch", side_effect=[[{}], [{}, {}, {}, {}]]), \
                 patch.object(scorer, "_parse_logprob_response", return_value=score):
                result = scorer.evaluate_episode_disagreements(
                    [{"step": 1, "action": "print(1)"}], [{"id": "item"}],
                    lambda *_: "test", lambda *_: "print(2)", "appworld", 1., .5,
                    max_stage2_steps=1)
            self.assertEqual(result["n_probed_steps"], 0)
            self.assertEqual(result["step_details"][0]["skip_reason"], reason)


if __name__ == "__main__":
    unittest.main(verbosity=2)
