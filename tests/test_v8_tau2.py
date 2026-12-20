#!/usr/bin/env python3
"""Offline unit & official tau2-bench integration tests for Module 3 (v8_tau2)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("TAU2_DATA_DIR", "/root/ww/tau2-bench/data")
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
os.environ["LOGURU_AUTOINIT"] = "False"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tau2_tage_core as core
import run_v8_tau2 as runner


class Tau2ActionsEqualTest(unittest.TestCase):
    def _tc(self, name: str, args: dict) -> str:
        return json.dumps({"action": "tool_call", "name": name, "arguments": args}, sort_keys=True)

    def _msg(self, content: str) -> str:
        return json.dumps({"action": "message", "content": content}, sort_keys=True)

    def test_tool_and_message_mismatch(self):
        self.assertFalse(core.tau2_actions_equal(self._tc("list_all_airports", {}), self._msg("Here are airports.")))

    def test_tool_name_and_args_normalization(self):
        self.assertFalse(core.tau2_actions_equal(
            self._tc("get_order_details", {"order_id": "#W1"}),
            self._tc("get_user_details", {"order_id": "#W1"}),
        ))
        self.assertFalse(core.tau2_actions_equal(
            self._tc("get_order_details", {"order_id": "#W1"}),
            self._tc("get_order_details", {"order_id": "#W2"}),
        ))
        self.assertTrue(core.tau2_actions_equal(
            self._tc("calculate", {"expression": "10 + 20", "n": 1}),
            self._tc("calculate", {"n": 1.0, "expression": "10+20"}),
        ))
        self.assertTrue(core.tau2_actions_equal(
            self._tc("transfer_to_human_agents", {"summary": "user wants refund"}),
            self._tc("transfer_to_human_agents", {"summary": "escalating refund request"}),
        ))

    def test_message_policy_tags_ids_and_paraphrase(self):
        # Paraphrase with identical policy tags and order ID -> equal
        self.assertTrue(core.tau2_actions_equal(
            self._msg("Unfortunately I cannot cancel order #W12345 due to policy."),
            self._msg("Sorry, order #W12345 cannot be cancelled under our policy."),
        ))
        # Policy flip (confirm vs refuse) -> unequal
        self.assertFalse(core.tau2_actions_equal(
            self._msg("I cannot cancel order #W12345 due to policy."),
            self._msg("Please confirm if you would like me to proceed with order #W12345."),
        ))
        # Order ID mismatch -> unequal
        self.assertFalse(core.tau2_actions_equal(
            self._msg("Could you confirm order #W12345?"),
            self._msg("Could you confirm order #W99999?"),
        ))
        # Price mismatch -> unequal
        self.assertFalse(core.tau2_actions_equal(
            self._msg("The refund amount is $50.00."),
            self._msg("The refund amount is $75.00."),
        ))


class Tau2ScorerAndLedgerTest(unittest.TestCase):
    def test_missing_logprob_vs_low_margin(self):
        scorer = core.Tau2TageScorer(core.Tau2MockTransport("airline"), "mock", mode="logprob")
        scorer.resolved_mode = "vllm_prompt_logprobs"
        step = [{"step": 1, "action_json": json.dumps({"action": "tool_call", "name": "a", "arguments": {}})}]
        node = [{"id": "sk_1", "type": "skill"}]
        for lp_val, expected_reason in ((None, "missing_logprob"), (-1.0, "low_margin")):
            with patch.object(scorer, "_call_raw_batch", side_effect=[
                [{"choices": [{"message": {"content": json.dumps({"action": "tool_call", "name": "b", "arguments": {}})}}]}],
                [{}, {}, {}, {}],
            ]), patch.object(scorer, "_parse_logprob_response", return_value=lp_val):
                res = scorer.evaluate_episode_disagreements(
                    step_records=step,
                    nodes=node,
                    format_prompt_fn=lambda *_: "p",
                    reward=1.0,
                    r_ref=0.5,
                    max_stage2_steps=1,
                )
            self.assertEqual(res["n_probed_steps"], 0)
            self.assertEqual(res["step_details"][0]["skip_reason"], expected_reason)

    def test_ledger_c8_c6_and_persistence(self):
        q = np.array([1.0, 0.0], dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "tage_ledger.json"
            led = core.Tau2TageLedger(c8_diff_threshold=0.0)
            for i in range(5):
                r = led.update_episode(["sk_a"], {"sk_a": 0.9}, 1.0, q, ep_idx=i, n_diff_steps=1, n_probed_steps=1, n_steps=3)
                self.assertTrue(r["anchor_added"])
            r_post_diff = led.update_episode(["sk_a"], {"sk_a": 0.9}, 0.0, q, ep_idx=5, n_diff_steps=1, n_probed_steps=1, n_steps=3)
            self.assertFalse(r_post_diff["anchor_added"])
            r_post_agree = led.update_episode(["sk_a"], {}, 0.0, q, ep_idx=6, n_diff_steps=0, n_probed_steps=0, n_steps=3)
            self.assertTrue(r_post_agree["anchor_added"])
            # Single-demotion C6 quarantine
            led2 = core.Tau2TageLedger(u_init=-0.4, c8_diff_threshold=0.0)
            qres = led2.update_episode(
                ["old_sk", "new_sk"],
                {"old_sk": 1.0, "new_sk": 1.0},
                0.0,
                q,
                ep_idx=10,
                n_diff_steps=1,
                n_probed_steps=1,
                n_steps=2,
                node_meta_map={"old_sk": {"created_ep": 1, "type": "skill"}, "new_sk": {"created_ep": 5, "type": "skill"}},
            )
            self.assertEqual(qres["quarantined_id"], "new_sk")
            self.assertEqual(qres["n_quarantined_total"], 1)
            led.save(p)
            loaded = core.Tau2TageLedger.load(p)
            self.assertEqual(loaded.episode_count, led.episode_count)
            self.assertEqual(loaded.anchor_rewards, led.anchor_rewards)


class Tau2IntegrationTest(unittest.TestCase):
    def setUp(self):
        stack = contextlib.ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        stack.enter_context(patch.object(runner, "RUNS_ROOT", self.root))

    def _run(self, worker: str, domain: str, split: str, tag: str) -> Path:
        argv = [
            "run_v8_tau2.py",
            "--worker", worker,
            "--domain", domain,
            "--split", split,
            "--run-tag", tag,
            "--transport", "mock",
            "--model", "mock-tau2",
        ]
        with patch.object(sys, "argv", argv):
            runner.main()
        return self.root / tag / worker

    def test_airline_base_all_five_workers_resume_and_summary(self):
        for wk in runner.V8_T2_WORKERS:
            folder = self._run(wk, "airline", "base", "air_case")
            log = folder / f"{wk}__r1.jsonl"
            rows = runner._load_jsonl(log)
            self.assertEqual(len(rows), 7)
            self.assertTrue(all(r["status"] == "success" and not r["error"] for r in rows))
            self.assertTrue(all(r["total_llm_calls"] == (
                r["actor_llm_calls"] + r["user_llm_calls"] + r["judge_llm_calls"] + r["extract_llm_calls"] + r["tage_calls"]
            ) for r in rows))
            if wk == "v8_t2_base":
                self.assertTrue(all(not r["memory_injected"] and r["retrieved_ids"] == [] for r in rows))
            elif wk == "v8_t2_noprune":
                self.assertTrue(all(r["n_quarantined_ledger"] == 0 and r["tage_calls"] == 0 for r in rows))
                total_added = sum(r["added_skills"] + r["added_mistakes"] for r in rows)
                self.assertGreaterEqual(rows[-1]["n_active_ledger"], 1)
                self.assertEqual(rows[-1]["n_active_ledger"], total_added)
            elif wk == "v8_t2_openloop":
                self.assertTrue(all(r["tage_mode"] == "openloop" and r["tage_calls"] == 0 for r in rows))
            elif wk == "v8_t2_tage":
                self.assertTrue(all(r["tage_mode"] == "vllm_prompt_logprobs" for r in rows))
                self.assertGreater(sum(r["tage_calls"] for r in rows), 0)
            else:
                self.assertTrue(all(r["tage_mode"] == "blackbox_flip" for r in rows))
                self.assertGreater(sum(r["tage_calls"] for r in rows), 0)

        # Idempotent rerun leaves JSONL byte-identical
        tage_log = self.root / "air_case/v8_t2_tage/v8_t2_tage__r1.jsonl"
        orig_bytes = tage_log.read_bytes()
        self._run("v8_t2_tage", "airline", "base", "air_case")
        self.assertEqual(tage_log.read_bytes(), orig_bytes)

        # Summary verification (mock transport must NOT write summary json/md)
        with patch.object(sys, "argv", ["run_v8_tau2.py", "--run-tag", "air_case", "--summarize-only"]):
            runner.main()
        self.assertFalse((self.root / "air_case/v8_tau2_summary.json").exists())

    def test_retail_train_test_frozen_invariants(self):
        for wk in ("v8_t2_base", "v8_t2_openloop", "v8_t2_tage", "v8_t2_mode_b"):
            folder = self._run(wk, "retail", "train_test", "ret_case")
            tr_rows = runner._load_jsonl(folder / "train" / f"{wk}__r1.jsonl")
            te_rows = runner._load_jsonl(folder / "test" / f"{wk}__r1.jsonl")
            self.assertEqual(len(tr_rows), 5)
            self.assertEqual(len(te_rows), 2)
            self.assertTrue(all(r["tage_calls"] == 0 and r["extract_llm_calls"] == 0 for r in te_rows))
            if wk != "v8_t2_base":
                sha = runner._state_hash(folder / "train")
                self.assertTrue(all(r["frozen_eval"] and r["train_state_sha256"] == sha for r in te_rows))
                self.assertTrue(all(r["memory_injected"] and r["retrieved_ids"] for r in te_rows))
        report, md = runner.summarize(self.root / "ret_case")
        self.assertEqual(len(report["arms"]), 4)
        self.assertEqual(report["eval_phase"], "test")
        self.assertIn("v8_t2_mode_b", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
