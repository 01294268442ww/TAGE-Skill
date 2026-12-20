#!/usr/bin/env python3
"""Offline tests for Module 1 read-only frozen AppWorld test_normal=168 evaluator."""
from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import appworld_c8 as c8
import run_v7_appworld as aw
import run_v7_frozen_baselines as fb
import run_v7_frozen_test as ft
import test_v7_train_dev as fixtures

TEST_NORMAL = fixtures.ids("tn", 56)


def episode(tid, pos, retrieval, *args):
    row, steps = fixtures.simulated_episode(tid, pos, retrieval, *args)
    event = dict(step=1, action_type="execute", code="print(1)", invalid=False, task_completed=False)
    row.update(
        memory_injected=bool(retrieval.formatted_memory),
        actor_input_tokens=15,
        actor_output_tokens=5,
        action_events=[event, dict(event, step=2)],
    )
    return row, steps


def blackbox_disagreements(**kwargs):
    return dict(
        mode="blackbox_flip",
        n_diff_steps=1,
        n_probed_steps=1,
        excl_by_id={n["id"]: 1.0 for n in kwargs["nodes"]},
        tage_calls=1,
        tage_input_tokens=1,
        tage_output_tokens=1,
        tage_reasoning_tokens=0,
        tage_latency_s=0.0,
        step_details=[],
    )


class FrozenTestEvaluatorTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(aw, "RUNS_ROOT", self.root))
        split_map = {"train": fixtures.TRAIN, "dev": fixtures.DEV, "test_normal": TEST_NORMAL}
        stack.enter_context(patch.object(aw, "_select_aw_task_ids", side_effect=split_map.__getitem__))
        stack.enter_context(patch.object(aw.Task, "load", side_effect=lambda tid, **_: SimpleNamespace(instruction=tid)))
        stack.enter_context(patch.object(aw, "_run_aw_episode", side_effect=episode))
        stack.enter_context(
            patch.object(aw, "make_tage_transport", side_effect=lambda *a, **k: fixtures.TageMockTransport("appworld", "synthetic"))
        )
        stack.enter_context(patch.object(aw, "get_success_extraction_prompt", return_value="{query}"))
        stack.enter_context(patch.object(aw, "get_failure_extraction_prompt", return_value="{query}"))
        stack.enter_context(
            patch.object(
                aw.OverheadModelAdapter,
                "__call__",
                lambda self, msgs: SimpleNamespace(content=msgs[0]["content"][0]["text"]),
            )
        )
        stack.enter_context(
            patch.object(
                aw.HyperSkillProvider,
                "_parse_extraction",
                lambda self, tid: {"skills": [{"name": tid}]},
            )
        )

    def _build_ckpts(self) -> dict[str, Path]:
        ckpts: dict[str, Path] = {}
        with patch.object(aw.TageScorer, "evaluate_episode_disagreements", side_effect=blackbox_disagreements):
            for ft_wk, fb_wk in (
                ("v7_aw_ft_noprune", "v7_aw_fb_noprune"),
                ("v7_aw_ft_openloop", "v7_aw_fb_openloop"),
                ("v7_aw_ft_mode_a", "v7_aw_fb_mode_b"),
                ("v7_aw_ft_mode_b", "v7_aw_fb_mode_b"),
            ):
                if fb_wk == "v7_aw_fb_mode_b" and "v7_aw_ft_mode_a" in ckpts:
                    ckpts[ft_wk] = ckpts["v7_aw_ft_mode_a"]
                    continue
                tag = f"src_{ft_wk}"
                argv = ["run_v7_frozen_baselines.py", "--worker", fb_wk, "--run-tag", tag, "--split", "train_dev", "--model", "synthetic", "--transport", "mock"]
                with patch.object(sys, "argv", argv):
                    fb.main()
                ckpts[ft_wk] = self.root / tag / fb_wk
        return ckpts

    def _eval(self, worker: str, ckpt: Path | None, tag: str = "ft_case") -> Path:
        argv = ["run_v7_frozen_test.py", "--worker", worker, "--run-tag", tag, "--split", "test_normal", "--model", "synthetic", "--transport", "mock"]
        if ckpt is not None:
            argv += ["--ckpt-dir", str(ckpt)]
        with patch.object(sys, "argv", argv), \
             patch.object(aw.TageLedger, "update_episode", side_effect=AssertionError), \
             patch.object(aw.AppWorldOnlineFlatStore, "ingest", side_effect=AssertionError), \
             patch.object(aw.TageScorer, "evaluate_episode_disagreements", side_effect=AssertionError):
            ft.main()
        return self.root / tag / worker

    def test_all_five_arms_resume_immutability_and_collect(self):
        ckpts = self._build_ckpts()
        hashes_before = {k: c8.state_hash(v / "train") for k, v in ckpts.items()}
        for wk in ft.FROZEN_TEST_WORKERS:
            folder = self._eval(wk, ckpts.get(wk))
            log = folder / f"{wk}__r1.jsonl"
            orig = log.read_bytes()
            rows = aw.load_existing_rows(log)
            self.assertEqual(len(rows), 3)
            # Idempotent rerun and mid-test resume leave bytes unchanged
            self._eval(wk, ckpts.get(wk))
            self.assertEqual(log.read_bytes(), orig)
            log.write_bytes(orig.splitlines(keepends=True)[0])
            self._eval(wk, ckpts.get(wk))
            self.assertEqual(log.read_bytes(), orig)
            if wk == "v7_aw_ft_base":
                self.assertTrue(all(not r["memory_injected"] and r["retrieved_ids"] == [] for r in rows))
            else:
                self.assertTrue(all(r["memory_injected"] and r["retrieved_ids"] for r in rows))
                self.assertEqual(c8.state_hash(ckpts[wk] / "train"), hashes_before[wk])
                self.assertTrue(all(r["train_state_sha256"] == hashes_before[wk] for r in rows))

        overrides = {k: str(v) for k, v in ckpts.items()}
        report, md = ft.collect(self.root / "ft_case", ckpt_overrides=overrides)
        self.assertEqual(len(report["arms"]), 5)
        self.assertEqual(len(report["contrasts"]), 7)
        self.assertIn("v7_aw_ft_mode_a", md)
        self.assertIn("v7_aw_ft_mode_b", md)

    def test_corrupted_checkpoint_rejected(self):
        ckpts = self._build_ckpts()
        p = ckpts["v7_aw_ft_openloop"] / "train/tage_ledger.json"
        p.write_text(p.read_text(encoding="utf-8") + " ", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "disagrees"):
            self._eval("v7_aw_ft_openloop", ckpts["v7_aw_ft_openloop"], tag="bad_ft")
        self.assertFalse((self.root / "bad_ft/v7_aw_ft_openloop/v7_aw_ft_openloop__r1.jsonl").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
