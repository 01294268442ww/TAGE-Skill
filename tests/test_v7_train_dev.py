"""Offline C8 protocol regressions. All episodes and model responses are synthetic."""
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
import run_v7_appworld as runner
import summarize_v7_c8 as summary
from tage_core import TageMockTransport


def ids(prefix, scenarios):
    return [f"{prefix}{i}_{j}" for i in range(scenarios) for j in range(1, 4)]


TRAIN, DEV = ids("train", 30), ids("dev", 19)
WK = next(iter(c8.C8_WORKERS))


def simulated_episode(tid, pos, retrieval, transport, *args):
    # Force disagreement in dev. A reset to global ep=0 would admit an extra anchor.
    success = pos == 0 or (tid in TRAIN and pos >= 3) or (tid in DEV and tid.endswith("_1"))
    return dict(task_id=tid, task_idx=pos, arm=retrieval.arm, status="success", error=None,
                correct=success, score=float(success), pass_count=int(success), fail_count=int(not success),
                model=transport.model_id, query=tid, steps=2, actor_llm_calls=2, actor_total_tokens=20,
                empty_code_actions=0, action_events=[], retrieval_debug=retrieval.debug), []


def disagreements(**kwargs):
    return dict(mode="vllm_prompt_logprobs", n_diff_steps=1, n_probed_steps=1,
                excl_by_id={n["id"]: 1. for n in kwargs["nodes"]}, tage_calls=1,
                tage_input_tokens=1, tage_output_tokens=1, tage_reasoning_tokens=0, tage_latency_s=0.)


class TrainDevTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(runner, "RUNS_ROOT", self.root))
        stack.enter_context(patch.object(runner, "_select_aw_task_ids", side_effect={"train": TRAIN, "dev": DEV}.__getitem__))
        stack.enter_context(patch.object(runner.Task, "load", side_effect=lambda tid, **_: SimpleNamespace(instruction=tid)))
        stack.enter_context(patch.object(runner, "_run_aw_episode", side_effect=simulated_episode))
        stack.enter_context(patch.object(runner.TageScorer, "evaluate_episode_disagreements", side_effect=disagreements))
        # No live transport can be constructed, even in the full-size configuration.
        stack.enter_context(patch.object(runner, "make_tage_transport",
                            side_effect=lambda *a, **k: TageMockTransport("appworld", "synthetic")))
        stack.enter_context(patch.object(runner, "get_success_extraction_prompt", return_value="{query}"))
        stack.enter_context(patch.object(runner, "get_failure_extraction_prompt", return_value="{query}"))
        stack.enter_context(patch.object(runner.OverheadModelAdapter, "__call__",
                            lambda self, msgs: SimpleNamespace(content=msgs[0]["content"][0]["text"])))
        stack.enter_context(patch.object(runner.HyperSkillProvider, "_parse_extraction",
                            lambda self, tid: {"skills": [{"name": tid}]}))

    def invoke(self, wk=WK, stop=0, tag="case", split="train_dev", transport="mock"):
        argv = ["runner", "--worker", wk, "--run-tag", tag, "--split", split, "--transport",
                transport, "--model", "synthetic", "--stop-after", str(stop)]
        with patch.object(sys, "argv", argv):
            runner.main()
        return self.root / tag / wk

    def test_full_size_grid_and_dev_only_metrics(self):
        for wk, tau in c8.C8_WORKERS.items():
            worker = self.invoke(wk, transport="stdio")
            train, dev = worker / "train", worker / "dev"
            rows = runner.load_existing_rows(dev / (wk + "__r1.jsonl"))
            self.assertEqual([r["task_idx"] for r in rows], list(range(90, 147)))
            self.assertEqual([r["split_idx"] for r in rows], list(range(57)))
            self.assertEqual(rows[0]["initial_state_sha256"], c8.state_hash(train))
            self.assertEqual(rows[0]["tage_anchor_added"], tau >= .5)
            first = runner.load_existing_rows(train / (wk + "__r1.jsonl"))[0]
            self.assertEqual(first["retrieval_debug"]["reason"], "empty_store")
            before = runner.TageLedger.load(train / "tage_ledger.json")
            after = runner.TageLedger.load(dev / "tage_ledger.json")
            self.assertEqual(after.episode_count, 147)
            self.assertEqual(sorted(e["created_ep"] for e in after.entries.values()), list(range(147)))
            self.assertEqual(before.episode_count, 90)
            self.assertTrue(before.quarantine_log)
            active = rows[0]["retrieval_debug"]["skills_meta"]
            self.assertTrue(active)
            for node in active:
                entry = before.entries[node["id"]]
                self.assertEqual(entry["status"], "active")
                self.assertEqual(node["u"], round(entry["u"], 4))
            self.assertEqual(len(before.entries), 90)
            self.assertEqual(before.c8_diff_threshold, tau)
            self.assertEqual(before.estimate_r_ref(TageMockTransport().embed_texts([DEV[0]])[0]),
                             rows[0]["tage_r_ref"])
        result = summary.collect(self.root / "case", DEV, TRAIN)
        self.assertEqual(len(result["arms"]), 4)
        for a in result["arms"]:
            self.assertEqual((a["n"], a["tgc_hits"], a["sgc_hits"]), (57, 19, 0))
            self.assertEqual(a["tokens"], 57 * 22)
        self.assertIn("dev 新增", summary.render(result))

    def test_resume_within_and_between_phases(self):
        folder = self.invoke(stop=4)
        self.assertFalse((folder / "dev").exists())
        self.invoke(stop=7)
        self.assertFalse((folder / "dev").exists())
        trained = c8.state_hash(folder / "train")
        self.invoke(stop=8)
        self.invoke()
        self.invoke()  # complete rerun is a no-op
        self.assertEqual(c8.state_hash(folder / "train"), trained)
        other = self.invoke(tag="continuous")
        for phase in ("train", "dev"):
            self.assertEqual(c8.state_hash(folder / phase), c8.state_hash(other / phase))
        for wk in list(c8.C8_WORKERS)[1:]:
            self.invoke(wk)
        report = summary.collect(self.root / "case", DEV, TRAIN)
        with self.assertRaisesRegex(ValueError, "mock"):
            summary.render(report)

    def test_mixed_or_damaged_state_is_rejected(self):
        a = self.invoke()
        b = self.invoke("v7_aw_c8_030")
        record = a / "dev/handoff.json"
        record.write_bytes((b / "dev/handoff.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "does not belong"):
            self.invoke()
        vecs = b / "train/flat_store/flat_vecs.npz"
        vecs.write_bytes(vecs.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "committed row"):
            self.invoke("v7_aw_c8_030")
        partial = self.invoke("v7_aw_c8_040", stop=8)
        log = partial / "dev/v7_aw_c8_040__r1.jsonl"
        first = json.loads(log.read_text())
        first["task_idx"] = 0
        log.write_text(json.dumps(first) + "\n")
        with self.assertRaisesRegex(ValueError, "wrong phase"):
            self.invoke("v7_aw_c8_040")

    def test_split_guards_and_cold_run_protection(self):
        for split in ("test_normal", "smoke4", "train"):
            with self.assertRaises(SystemExit):
                self.invoke(split=split)
        with self.assertRaises(SystemExit):
            self.invoke("v7_aw_tage")
        with self.assertRaises(ValueError):
            c8.train_dev_tasks(TRAIN[:-1], DEV, False)
        with self.assertRaisesRegex(ValueError, "overlap"):
            c8.train_dev_tasks(TRAIN, TRAIN[:3] + DEV[3:], False)
        cold = self.invoke(stop=7, split="dev")
        saved = c8.state_hash(cold)
        with self.assertRaisesRegex(RuntimeError, "configuration mismatch"):
            self.invoke()
        self.assertFalse((cold / "train").exists())
        self.assertEqual(c8.state_hash(cold), saved)


if __name__ == "__main__":
    unittest.main(verbosity=2)
