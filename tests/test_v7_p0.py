"""Offline unit and mock integration tests for P0 (Exp 3A, ACE, ReasoningBank) and P1 (test_challenge)."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import uuid

import pytest

sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import appworld_c8 as c8
import run_v7_appworld as aw
import run_v7_exp3a_pruning as exp3a
import run_v7_external_baselines as ext
import run_v7_frozen_challenge as fc


def test_exp3a_real_checkpoint_masks_readonly() -> None:
    mb_dir = aw.RUNS_ROOT / exp3a.MODE_B_SRC / "train"
    np_dir = aw.RUNS_ROOT / exp3a.NOPRUNE_SRC / "train"
    mb_sha_before = c8.state_hash(mb_dir)
    np_sha_before = c8.state_hash(np_dir)

    _, led_ka, info_ka = exp3a.read_memory_masked("exp3a_mb_keepall", mb_dir, mb_sha_before, 90)
    assert info_ka["pool_total"] == 198
    assert info_ka["kept_count"] == 198 and info_ka["dropped_count"] == 0
    assert all(v["status"] == "active" for v in led_ka.entries.values())

    _, led_r1, info_r1 = exp3a.read_memory_masked("exp3a_mb_rand_s42", mb_dir, mb_sha_before, 90)
    _, _, info_r1_repeat = exp3a.read_memory_masked("exp3a_mb_rand_s42", mb_dir, mb_sha_before, 90)
    _, _, info_r2 = exp3a.read_memory_masked("exp3a_mb_rand_s43", mb_dir, mb_sha_before, 90)
    assert info_r1["kept_count"] == 125 and info_r1["dropped_count"] == 73
    assert info_r1["mask_sha256"] == info_r1_repeat["mask_sha256"]
    assert info_r1["mask_sha256"] != info_r2["mask_sha256"]
    assert sum(1 for v in led_r1.entries.values() if v["status"] == "active") == 125

    _, led_inv, info_inv = exp3a.read_memory_masked("exp3a_mb_inverted", mb_dir, mb_sha_before, 90)
    assert info_inv["kept_count"] == 73 and info_inv["dropped_count"] == 125
    orig_mb = aw.TageLedger.load(mb_dir / "tage_ledger.json")
    orig_active = {k for k, v in orig_mb.entries.items() if v["status"] == "active"}
    orig_quar = {k for k, v in orig_mb.entries.items() if v["status"] != "active"}
    assert set(info_inv["kept_ids"]) == orig_quar
    assert set(info_inv["dropped_ids"]) == orig_active
    assert sum(1 for v in led_inv.entries.values() if v["status"] == "active") == 73

    _, led_np, info_np = exp3a.read_memory_masked("exp3a_np_rand_s42", np_dir, np_sha_before, 90)
    assert info_np["pool_total"] == 185
    assert info_np["kept_count"] == 125 and info_np["dropped_count"] == 60
    assert sum(1 for v in led_np.entries.values() if v["status"] == "active") == 125

    assert c8.state_hash(mb_dir) == mb_sha_before
    assert c8.state_hash(np_dir) == np_sha_before


def test_ace_helpers_and_no_gt_leakage() -> None:
    helpers = ext.load_ace_helpers()
    assert ext.count_playbook_bullets(ext.EMPTY_ACE_PLAYBOOK, helpers["parse_playbook_line"]) == 0
    raw = '```json\n{"reasoning": "ok", "operations": [{"type": "ADD", "section": "verification_checklist", "content": "Always paginate with while True"}, {"type": "DELETE", "section": "others", "content": "ignore"}]}\n```'
    parsed = helpers["extract_json_from_text"](raw, "operations")
    ops = ext.filter_curator_ops(parsed)
    assert len(ops) == 1 and ops[0]["section"] == "verification_checklist"
    pb, nxt = helpers["apply_curator_operations"](ext.EMPTY_ACE_PLAYBOOK, ops, 1)
    assert nxt == 2
    assert ext.count_playbook_bullets(pb, helpers["parse_playbook_line"]) == 1
    assert "Always paginate with while True" in pb

    ref_tpl, cur_tpl = ext.load_ace_prompts()
    updated_pb, nxt2, stats = ext._run_ace_update(
        transport=None,
        helpers=helpers,
        ref_prompt_tpl=ref_tpl,
        cur_prompt_tpl=cur_tpl,
        playbook_text=pb,
        next_id=nxt,
        query="Test instruction",
        actions=[{"step": 1, "code": "print(1)", "output": "1"}],
        is_correct=False,
        pass_count=0,
        fail_count=1,
        overhead_max_tokens=1024,
        is_mock=True,
    )
    assert nxt2 == 3 and stats["n_bullets"] == 2 and stats["ops_applied"] == 1
    assert "Mock rule" in updated_pb


def test_rb_markdown_parser() -> None:
    sample = (
        "Thinking first...\n"
        "# Memory Item 1\n"
        "## Title Paginate all list calls\n"
        "## Description Use when fetching lists of arbitrary length.\n"
        "## Content Always increment page_index until the API returns an empty list.\n\n"
        "# Memory Item 2\n"
        "## Title Resolve identities via Phone\n"
        "## Description Use when finding friends or roommates.\n"
        "## Content Query Phone contacts instead of parsing transaction descriptions.\n"
        "# Memory Item 3\n"
        "## Title Paginate all list calls\n"
        "## Description Duplicate title should be ignored.\n"
        "## Content Duplicate.\n"
        "# Memory Item 4\n"
        "## Title Third unique\n"
        "## Description Keep.\n"
        "## Content Check types.\n"
        "# Memory Item 5\n"
        "## Title Fourth exceeds cap\n"
        "## Description Drop.\n"
        "## Content Drop.\n"
    )
    items = ext.parse_rb_items(sample, max_items=3)
    assert len(items) == 3
    assert items[0]["title"] == "Paginate all list calls"
    assert items[1]["title"] == "Resolve identities via Phone"
    assert items[2]["title"] == "Third unique"


def test_challenge_split_disjoint() -> None:
    tc_ids = fc._select_test_challenge_ids(is_mock=False)
    assert len(tc_ids) == 417
    assert len({t.rsplit("_", 1)[0] for t in tc_ids}) == 139


def test_mock_end_to_end_exp3a_external_and_challenge() -> None:
    uid = uuid.uuid4().hex[:8]
    tag_ext = f"pytest_ext_{uid}"
    tag_ext_te = f"pytest_ext_te_{uid}"
    tag_3a = f"pytest_exp3a_{uid}"
    tag_fc = f"pytest_fc_{uid}"
    try:
        # 1. External baselines train_test + summary + test_only reuse
        for wk in ("v7_aw_ext_ace", "v7_aw_ext_rb"):
            ext.run_worker(SimpleNamespace(
                worker=wk, split="test_normal", phase="train_test", src_run_tag="",
                run_tag=tag_ext, transport="mock", model="mock-appworld", embed_model="mock",
                base_url="", max_steps=3, max_tokens=1024, overhead_max_tokens=1024,
                temperature=0.0, disable_thinking=True, top_k=8,
            ))
        rep_ext, _ = ext.collect(aw.RUNS_ROOT / tag_ext)
        assert len(rep_ext["arms"]) == 2
        for a in rep_ext["arms"]:
            assert a["train_n"] == 3 and a["n_test"] == 3 and a["err"] == 0 and a["pool_size"] >= 1

        # Test-only reuse against test_challenge (no retraining)
        ext.run_worker(SimpleNamespace(
            worker="v7_aw_ext_rb", split="test_challenge", phase="test_only", src_run_tag=tag_ext,
            run_tag=tag_ext_te, transport="mock", model="mock-appworld", embed_model="mock",
            base_url="", max_steps=3, max_tokens=1024, overhead_max_tokens=1024,
            temperature=0.0, disable_thinking=True, top_k=8,
        ))
        rep_te, _ = ext.collect(aw.RUNS_ROOT / tag_ext_te)
        assert len(rep_te["arms"]) == 1 and rep_te["arms"][0]["n_test"] == 3

        # 2. Exp 3A mock against real Mode B & NoPrune checkpoints (read-only!)
        for wk in ("exp3a_mb_keepall", "exp3a_mb_rand_s42", "exp3a_mb_inverted", "exp3a_np_rand_s42"):
            exp3a.evaluate(SimpleNamespace(
                worker=wk, ckpt_dir="", split="test_normal", run_tag=tag_3a,
                transport="mock", model="mock-appworld", embed_model="mock", base_url="",
                max_steps=3, max_tokens=1024, overhead_max_tokens=1024,
                temperature=0.0, disable_thinking=True, top_k=8,
            ))
        rep_3a, _ = exp3a.collect(aw.RUNS_ROOT / tag_3a)
        assert len(rep_3a["arms"]) == 4

        # 3. Frozen test_challenge mock against all 5 real arms (read-only!)
        for wk in fc.FROZEN_CHALLENGE_WORKERS:
            fc.evaluate(SimpleNamespace(
                worker=wk, ckpt_dir="", split="test_challenge", run_tag=tag_fc,
                transport="mock", model="mock-appworld", embed_model="mock", base_url="",
                max_steps=3, max_tokens=1024, overhead_max_tokens=1024,
                temperature=0.0, disable_thinking=True, top_k=8,
            ))
        rep_fc, _ = fc.collect(aw.RUNS_ROOT / tag_fc)
        assert len(rep_fc["arms"]) == 5
    finally:
        for t in (tag_ext, tag_ext_te, tag_3a, tag_fc):
            shutil.rmtree(aw.RUNS_ROOT / t, ignore_errors=True)
