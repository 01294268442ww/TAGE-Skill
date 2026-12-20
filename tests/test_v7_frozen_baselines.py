#!/usr/bin/env python3
"""Synthetic-only tests for matched AppWorld train -> frozen dev baselines."""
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
import test_v7_train_dev as fixtures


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


class FrozenBaselinesTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(aw, "RUNS_ROOT", self.root))
        stack.enter_context(
            patch.object(aw, "_select_aw_task_ids", side_effect={"train": fixtures.TRAIN, "dev": fixtures.DEV}.__getitem__)
        )
        stack.enter_context(
            patch.object(aw.Task, "load", side_effect=lambda tid, **_: SimpleNamespace(instruction=tid))
        )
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

    def invoke(self, worker, split="train_dev", tag="case", transport="mock"):
        argv = [
            "run_v7_frozen_baselines.py",
            "--worker", worker,
            "--run-tag", tag,
            "--split", split,
            "--model", "synthetic",
            "--transport", transport,
        ]
        with patch.object(sys, "argv", argv):
            fb.main()
        return self.root / tag / worker

    def test_all_four_workers_and_collect(self):
        with patch.object(aw.TageScorer, "evaluate_episode_disagreements", side_effect=blackbox_disagreements):
            for wk, spec in fb.BASELINE_WORKERS.items():
                folder = self.invoke(wk, split="train_dev")
                dev_log = folder / "frozen_dev" / f"{wk}__r1.jsonl"
                dev_rows = aw.load_existing_rows(dev_log)
                self.assertEqual(len(dev_rows), 3)
                if not spec["has_train"]:
                    self.assertFalse((folder / "train").exists())
                    self.assertEqual([r["task_idx"] for r in dev_rows], [0, 1, 2])
                    self.assertTrue(all(not r["memory_injected"] and r["retrieved_ids"] == [] for r in dev_rows))
                    self.assertTrue(all(r["embed_calls"] == 0 and r["train_state_sha256"] is None for r in dev_rows))
                else:
                    tr_dir = folder / "train"
                    tr_rows = aw.load_existing_rows(tr_dir / f"{wk}__r1.jsonl")
                    self.assertEqual(len(tr_rows), 7)
                    ck = c8.state_hash(tr_dir)
                    self.assertEqual([r["task_idx"] for r in dev_rows], [7, 8, 9])
                    self.assertTrue(all(r["memory_injected"] and r["retrieved_ids"] for r in dev_rows))
                    self.assertTrue(all(r["train_state_sha256"] == ck and r["tage_calls"] == 0 for r in dev_rows))
                    self.assertFalse((folder / "frozen_dev/tage_ledger.json").exists())
                    self.assertFalse((folder / "frozen_dev/flat_store").exists())
                    if spec["noprune"]:
                        ledger = aw.TageLedger.load(tr_dir / "tage_ledger.json")
                        self.assertEqual(ledger.episode_count, 7)
                        self.assertEqual(len(ledger.quarantine_log), 0)
                        self.assertTrue(all(r["n_quarantined_ledger"] == 0 and r["quarantined_id"] is None for r in tr_rows))
                        self.assertTrue(all(r["tage_mode"] == "noprune" and r["tage_calls"] == 0 for r in tr_rows))
                    elif spec["openloop"]:
                        self.assertTrue(all(r["tage_mode"] == "openloop" and r["tage_calls"] == 0 for r in tr_rows))
                    else:
                        self.assertTrue(all(r["tage_mode"] == "blackbox_flip" and r["c8_diff_threshold"] == 0.0 for r in tr_rows))
                        self.assertGreater(sum(r["tage_calls"] for r in tr_rows), 0)

        report, md = fb.collect(self.root / "case")
        self.assertEqual(len(report["arms"]), 4)
        self.assertEqual([a["dev_calls_ep"] for a in report["arms"]], [2.0] * 4)
        self.assertEqual([a["dev_updates"] for a in report["arms"]], [0] * 4)
        self.assertIn("v7_aw_fb_openloop", md)

        # Summarize-only CLI path must succeed cleanly in mock mode without writing tables
        with patch.object(sys, "argv", ["run_v7_frozen_baselines.py", "--run-tag", "case", "--summarize-only"]):
            fb.main()
        self.assertFalse((self.root / "case/v7_aw_frozen_baselines_summary.json").exists())

    def test_idempotent_rerun_resume_and_frozen_invariants(self):
        with patch.object(aw.TageScorer, "evaluate_episode_disagreements", side_effect=blackbox_disagreements):
            for wk in ("v7_aw_fb_base", "v7_aw_fb_noprune", "v7_aw_fb_openloop", "v7_aw_fb_mode_b"):
                folder = self.invoke(wk, split="train_dev", tag="resume_case")
                spec = fb.BASELINE_WORKERS[wk]
                ck = c8.state_hash(folder / "train") if spec["has_train"] else None
                log = folder / "frozen_dev" / f"{wk}__r1.jsonl"
                original = log.read_bytes()
                # Re-running complete worker is an idempotent no-op without mutating train or dev
                with patch.object(aw.TageLedger, "update_episode", side_effect=AssertionError), \
                     patch.object(aw.AppWorldOnlineFlatStore, "ingest", side_effect=AssertionError), \
                     patch.object(aw.TageScorer, "evaluate_episode_disagreements", side_effect=AssertionError):
                    self.invoke(wk, split="dev", tag="resume_case")
                    self.assertEqual(log.read_bytes(), original)
                    # Truncate dev jsonl to 1 row and resume: must never call train update functions
                    log.write_bytes(original.splitlines(keepends=True)[0])
                    self.invoke(wk, split="dev", tag="resume_case")
                    self.assertEqual(log.read_bytes(), original)
                if spec["has_train"]:
                    self.assertEqual(ck, c8.state_hash(folder / "train"))

    def test_corrupt_train_and_test_split_rejected(self):
        with patch.object(aw.TageScorer, "evaluate_episode_disagreements", side_effect=blackbox_disagreements):
            folder = self.invoke("v7_aw_fb_openloop", split="train_dev", tag="bad_case")
            shutil_rm = folder / "frozen_dev"
            for p in list(shutil_rm.iterdir()):
                p.unlink()
            shutil_rm.rmdir()
            led_path = folder / "train/tage_ledger.json"
            led_path.write_text(led_path.read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "saved state disagrees"):
                self.invoke("v7_aw_fb_openloop", split="dev", tag="bad_case")
            self.assertFalse((folder / "frozen_dev").exists())

        with self.assertRaises(SystemExit):
            self.invoke("v7_aw_fb_base", split="test_normal", tag="reject_test")


if __name__ == "__main__":
    unittest.main(verbosity=2)
