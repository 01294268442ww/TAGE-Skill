#!/usr/bin/env python3
"""Experiment 3A: Zero-retraining controlled same-pool snapshot pruning on AppWorld.

Mounts existing read-only train=90 checkpoints and applies strictly in-memory
keep/drop masks without modifying any checkpoint or protected v7 file:

Mode B pool (198 entries: 125 active + 73 quarantined):
  - exp3a_mb_keepall   : keep all 198, drop 0
  - exp3a_mb_rand_s42  : random keep 125, drop 73 (seed 42)
  - exp3a_mb_rand_s43  : random keep 125, drop 73 (seed 43)
  - exp3a_mb_rand_s44  : random keep 125, drop 73 (seed 44)
  - exp3a_mb_inverted  : keep only the 73 TAGE-quarantined entries, drop the 125 active

Flat-NoPrune pool (185 entries: all active):
  - exp3a_np_rand_s42  : random keep 125, drop 60 (seed 42)
  - exp3a_np_rand_s43  : random keep 125, drop 60 (seed 43)
  - exp3a_np_rand_s44  : random keep 125, drop 60 (seed 44)
"""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import fcntl
import hashlib
import json
from math import comb
from pathlib import Path
import random
import re
import shutil
import statistics
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

import appworld_c8 as c8
import run_v7_appworld as aw

MODE_B_SRC = "colab_v7_aw_frozen_baselines_20261220_r1/v7_aw_fb_mode_b"
NOPRUNE_SRC = "colab_v7_aw_frozen_baselines_20261220_r1/v7_aw_fb_noprune"
DEFAULT_REF_TEST_TAG = "colab_v7_aw_frozen_test168_20261220_r1"

EXP3A_WORKERS: dict[str, dict[str, Any]] = {
    "exp3a_mb_keepall": {
        "label": "Mode B Pool Keep-All (198/0)",
        "pool": "mode_b",
        "mode": "keepall",
        "seed": None,
        "drop_n": 0,
        "default_src": MODE_B_SRC,
    },
    "exp3a_mb_rand_s42": {
        "label": "Mode B Pool Random-125 s42",
        "pool": "mode_b",
        "mode": "random",
        "seed": 42,
        "drop_n": 73,
        "default_src": MODE_B_SRC,
    },
    "exp3a_mb_rand_s43": {
        "label": "Mode B Pool Random-125 s43",
        "pool": "mode_b",
        "mode": "random",
        "seed": 43,
        "drop_n": 73,
        "default_src": MODE_B_SRC,
    },
    "exp3a_mb_rand_s44": {
        "label": "Mode B Pool Random-125 s44",
        "pool": "mode_b",
        "mode": "random",
        "seed": 44,
        "drop_n": 73,
        "default_src": MODE_B_SRC,
    },
    "exp3a_mb_inverted": {
        "label": "Mode B Pool Inverted-TAGE (73/125)",
        "pool": "mode_b",
        "mode": "inverted",
        "seed": None,
        "drop_n": 125,
        "default_src": MODE_B_SRC,
    },
    "exp3a_np_rand_s42": {
        "label": "NoPrune Pool Random-125 s42",
        "pool": "noprune",
        "mode": "random",
        "seed": 42,
        "drop_n": 60,
        "default_src": NOPRUNE_SRC,
    },
    "exp3a_np_rand_s43": {
        "label": "NoPrune Pool Random-125 s43",
        "pool": "noprune",
        "mode": "random",
        "seed": 43,
        "drop_n": 60,
        "default_src": NOPRUNE_SRC,
    },
    "exp3a_np_rand_s44": {
        "label": "NoPrune Pool Random-125 s44",
        "pool": "noprune",
        "mode": "random",
        "seed": 44,
        "drop_n": 60,
        "default_src": NOPRUNE_SRC,
    },
}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mask_hash(kept_ids: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(kept_ids)).encode("utf-8")).hexdigest()


def _compact_events(actions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "step": a["step"],
            "action_type": a["action_type"],
            "code": a["code"][:800],
            "invalid": a["invalid"],
            "task_completed": a["task_completed"],
            **({"raw_head": a["raw_head"]} if "raw_head" in a else {}),
        }
        for a in actions
    ]


def _select_eval_ids(split: str, is_mock: bool) -> list[str]:
    tr_ids = aw._select_aw_task_ids("train")
    dv_ids = aw._select_aw_task_ids("dev")
    tn_ids = aw._select_aw_task_ids("test_normal")
    if split == "test_normal":
        groups = Counter(t.rsplit("_", 1)[0] for t in tn_ids)
        require(
            len(tn_ids) == 168 and len(set(tn_ids)) == 168 and set(groups.values()) == {3},
            f"Expected 168 unique test_normal tasks in 56 triples, got n={len(tn_ids)} sc={len(groups)}",
        )
        require(not (set(groups) & {t.rsplit("_", 1)[0] for t in tr_ids}), "test_normal overlaps train")
        require(not (set(groups) & {t.rsplit("_", 1)[0] for t in dv_ids}), "test_normal overlaps dev")
        return tn_ids[:3] if is_mock else tn_ids
    if split == "dev":
        groups = Counter(t.rsplit("_", 1)[0] for t in dv_ids)
        require(len(dv_ids) == 57 and len(set(dv_ids)) == 57 and set(groups.values()) == {3}, "Invalid dev split")
        return dv_ids[:3] if is_mock else dv_ids
    raise ValueError(f"Unsupported split: {split}")


def _resolve_src_dir(worker: str, ckpt_dir_override: str = "") -> Path:
    if ckpt_dir_override:
        return Path(ckpt_dir_override).resolve()
    return aw.RUNS_ROOT / str(EXP3A_WORKERS[worker]["default_src"])


def _inspect_checkpoint(worker: str, src_dir: Path, is_mock: bool) -> dict[str, Any]:
    train_dir = src_dir / "train"
    require(train_dir.is_dir(), f"{worker}: missing train dir {train_dir}")
    tr_logs = sorted(train_dir.glob("*__r1.jsonl"))
    require(len(tr_logs) == 1, f"{worker}: expected 1 train jsonl in {train_dir}, got {len(tr_logs)}")
    tr_log = tr_logs[0]
    tr_rows = aw.load_existing_rows(tr_log)
    require(bool(tr_rows), f"{worker}: empty train log {tr_log}")
    if not is_mock:
        require(len(tr_rows) == 90, f"{worker}: expected 90 train rows, got {len(tr_rows)}")
    cur_sha = c8.state_hash(train_dir)
    require(tr_rows[-1].get("state_sha256") == cur_sha, f"{worker}: train state disagrees with last row")
    try:
        rel = str(src_dir.relative_to(aw.RUNS_ROOT))
    except ValueError:
        rel = str(src_dir)
    return {
        "source_checkpoint_rel": rel,
        "train_n": len(tr_rows),
        "train_state_sha256": cur_sha,
        "train_log_sha256": digest(tr_log),
        "train_rows": tr_rows,
    }


def read_memory_masked(
    worker: str,
    train_dir: Path,
    expected_sha: str,
    expected_episodes: int,
    is_mock: bool = False,
) -> tuple[SimpleNamespace, aw.TageLedger, dict[str, Any]]:
    require(c8.state_hash(train_dir) == expected_sha, "Training state changed")
    ledger_orig = aw.TageLedger.load(train_dir / "tage_ledger.json")
    meta = json.loads((train_dir / "flat_store/flat_store.json").read_text(encoding="utf-8"))
    with np.load(train_dir / "flat_store/flat_vecs.npz", allow_pickle=False) as f:
        vectors = f["vecs"]
    vectors.flags.writeable = False
    require(
        meta["episode_count"] == ledger_orig.episode_count == expected_episodes
        and len(meta["nodes"]) == len(vectors)
        and {x["id"] for x in meta["nodes"]} == set(ledger_orig.entries),
        "Inconsistent frozen memory checkpoint",
    )

    spec = EXP3A_WORKERS[worker]
    all_ids = sorted(str(k) for k in ledger_orig.entries.keys())
    orig_active = {str(k) for k, v in ledger_orig.entries.items() if v.get("status") == "active"}
    orig_quar = {str(k) for k, v in ledger_orig.entries.items() if v.get("status") != "active"}

    mode = spec["mode"]
    if mode == "keepall":
        kept_ids = list(all_ids)
        dropped_ids: list[str] = []
    elif mode == "inverted":
        require(bool(orig_quar) or is_mock, f"{worker}: empty quarantined pool cannot invert")
        kept_ids = sorted(orig_quar)
        dropped_ids = sorted(orig_active)
    elif mode == "random":
        drop_n = int(spec["drop_n"])
        if is_mock and drop_n >= len(all_ids):
            drop_n = max(1, len(all_ids) // 2) if len(all_ids) > 1 else 0
        require(0 <= drop_n < len(all_ids), f"{worker}: invalid drop_n={drop_n} for pool={len(all_ids)}")
        rng = random.Random(int(spec["seed"]))
        dropped_set = set(rng.sample(all_ids, drop_n))
        dropped_ids = sorted(dropped_set)
        kept_ids = [nid for nid in all_ids if nid not in dropped_set]
    else:
        raise ValueError(f"Unknown mask mode: {mode}")

    kept_set = set(kept_ids)
    ledger = copy.deepcopy(ledger_orig)
    for nid, ent in ledger.entries.items():
        ent["status"] = "active" if str(nid) in kept_set else "quarantined"

    mask_info = {
        "pool_total": len(all_ids),
        "kept_count": len(kept_ids),
        "dropped_count": len(dropped_ids),
        "mask_sha256": _mask_hash(kept_ids),
        "kept_ids": kept_ids,
        "dropped_ids": dropped_ids,
        "orig_active_count": len(orig_active),
        "orig_quar_count": len(orig_quar),
    }
    return SimpleNamespace(nodes=meta["nodes"], vecs=vectors), ledger, mask_info


def _mock_query_vec(instruction: str, dim: int) -> np.ndarray:
    seed = int(hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _check_rows(rows: list[dict[str, Any]], cfg: dict[str, Any], eval_ids: list[str]) -> None:
    require([r["task_id"] for r in rows] == eval_ids[: len(rows)], "Missing, repeated, or reordered eval task")
    offset = int(cfg["train_n"])
    for i, r in enumerate(rows):
        require(
            r["arm"] == cfg["worker"]
            and r["split"] == cfg["split"]
            and r["split_idx"] == i
            and r["task_idx"] == offset + i
            and r["status"] == "success"
            and not r["error"]
            and r["model"] == cfg["model"]
            and r["max_steps"] == cfg["max_steps"]
            and r["max_tokens"] == cfg["max_tokens"]
            and r["dev_policy"] == "frozen"
            and r["train_state_sha256"] == cfg["train_state_sha256"]
            and r["mask_sha256"] == cfg["mask_sha256"]
            and r["kept_count"] == cfg["kept_count"]
            and r["dropped_count"] == cfg["dropped_count"]
            and r["correct"] == (r["fail_count"] == 0)
            and r["pass_count"] + r["fail_count"] > 0
            and 0 < r["steps"] == len(r["action_events"]) == r["actor_llm_calls"] == r["total_llm_calls"] <= cfg["max_steps"]
            and r["total_tokens"] == r["actor_input_tokens"] + r["actor_output_tokens"]
            and r["overhead_llm_calls"] == r["extract_llm_calls"] == r["tage_calls"] == 0
            and not r["tage_updates"]
            and not r["tage_anchor_added"]
            and not r["quarantined_id"],
            f"{cfg['worker']}: invalid exp3a row {i}",
        )
        require(r["embed_calls"] in (0, 1) and len(r["actor_query_vector"] or []) > 0, f"{cfg['worker']}: missing query vec row {i}")
        if cfg["transport"] != "mock":
            require(r["embed_calls"] == 1, f"{cfg['worker']}: expected 1 embed call row {i}")


def _exact_mcnemar(a_hits: list[int], b_hits: list[int]) -> tuple[int, int, float]:
    w = sum(1 for x, y in zip(a_hits, b_hits) if x and not y)
    l = sum(1 for x, y in zip(a_hits, b_hits) if y and not x)
    n = w + l
    if n == 0:
        return 0, 0, 1.0
    p = min(1.0, 2.0 * sum(comb(n, k) for k in range(min(w, l) + 1)) / (2**n))
    return w, l, p


def _loso_delta_range(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> tuple[float, float]:
    sc_ids = sorted({r["task_id"].rsplit("_", 1)[0] for r in a_rows})
    if len(sc_ids) <= 1:
        ha = [int(r["correct"]) for r in a_rows]
        hb = [int(r["correct"]) for r in b_rows]
        d = round(100.0 * (sum(ha) - sum(hb)) / len(ha), 2)
        return d, d
    deltas = []
    for drop_sc in sc_ids:
        sa = [int(r["correct"]) for r in a_rows if r["task_id"].rsplit("_", 1)[0] != drop_sc]
        sb = [int(r["correct"]) for r in b_rows if r["task_id"].rsplit("_", 1)[0] != drop_sc]
        deltas.append(100.0 * (sum(sa) / len(sa) - sum(sb) / len(sb)))
    return round(min(deltas), 2), round(max(deltas), 2)


def _scenario_wtl(a_rows: list[dict[str, Any]], b_rows: list[dict[str, Any]]) -> str:
    by_a: dict[str, int] = {}
    by_b: dict[str, int] = {}
    for ra, rb in zip(a_rows, b_rows):
        sc = ra["task_id"].rsplit("_", 1)[0]
        by_a[sc] = by_a.get(sc, 0) + int(ra["correct"])
        by_b[sc] = by_b.get(sc, 0) + int(rb["correct"])
    w = sum(1 for sc in by_a if by_a[sc] > by_b[sc])
    t = sum(1 for sc in by_a if by_a[sc] == by_b[sc])
    l = sum(1 for sc in by_a if by_a[sc] < by_b[sc])
    return f"{w}/{t}/{l}"


def _skill_and_fail_pct(
    eval_rows: list[dict[str, Any]],
    node_map: dict[str, dict[str, Any]],
    tr_ok_by_ep: dict[int, bool],
) -> tuple[float | None, float | None]:
    ret_ids = [nid for r in eval_rows for nid in (r.get("retrieved_ids") or [])]
    if not ret_ids:
        return None, None
    sk = sum(1 for nid in ret_ids if node_map[nid]["type"] == "skill")
    ff = sum(1 for nid in ret_ids if not tr_ok_by_ep.get(int(node_map[nid]["created_ep"]), True))
    return round(100.0 * sk / len(ret_ids), 1), round(100.0 * ff / len(ret_ids), 1)


def _load_ref_arm(ref_tag: str, arm_name: str, eval_ids: list[str]) -> list[dict[str, Any]] | None:
    path = aw.RUNS_ROOT / ref_tag / arm_name / f"{arm_name}__r1.jsonl"
    if not path.is_file():
        return None
    rows = aw.load_existing_rows(path)
    if len(rows) != len(eval_ids) or [r["task_id"] for r in rows] != eval_ids:
        return None
    return rows


def collect(
    root: Path,
    ref_test_tag: str = DEFAULT_REF_TEST_TAG,
    ckpt_overrides: dict[str, str] | None = None,
) -> tuple[dict[str, Any], str]:
    present = [wk for wk in EXP3A_WORKERS if (root / wk / "run_config.json").is_file()]
    require(bool(present), f"No completed Exp 3A worker dirs found in {root}")

    ignore_keys = {
        "worker", "arm", "label", "pool", "mode", "seed", "drop_n",
        "source_checkpoint_rel", "train_n", "train_state_sha256", "train_log_sha256",
        "pool_total", "kept_count", "dropped_count", "mask_sha256",
    }
    common: dict[str, Any] | None = None
    arms: list[dict[str, Any]] = []
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}

    for wk in present:
        spec = EXP3A_WORKERS[wk]
        folder = root / wk
        cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        is_mock = cfg["transport"] == "mock"
        eval_ids = _select_eval_ids(cfg["split"], is_mock)
        require(cfg["worker"] == wk and cfg["n_tasks"] == len(eval_ids) and cfg["order_sha256"] == c8.order_hash(eval_ids), f"{wk}: config mismatch")
        shared = {k: v for k, v in cfg.items() if k not in ignore_keys}
        if common is None:
            common = shared
        require(shared == common, f"{wk}: unequal settings vs peers")
        rows = aw.load_existing_rows(folder / f"{wk}__r1.jsonl")
        require(len(rows) == len(eval_ids), f"{wk}: incomplete ({len(rows)}/{len(eval_ids)})")
        _check_rows(rows, cfg, eval_ids)

        override = (ckpt_overrides or {}).get(wk, "")
        src_dir = _resolve_src_dir(wk, override)
        info = _inspect_checkpoint(wk, src_dir, is_mock)
        require(info["train_state_sha256"] == cfg["train_state_sha256"], f"{wk}: train state changed")
        store, ledger, mask_info = read_memory_masked(wk, src_dir / "train", cfg["train_state_sha256"], info["train_n"], is_mock=is_mock)
        require(
            mask_info["mask_sha256"] == cfg["mask_sha256"]
            and mask_info["kept_count"] == cfg["kept_count"]
            and mask_info["dropped_count"] == cfg["dropped_count"],
            f"{wk}: mask replay mismatch",
        )
        for r in rows:
            q = np.asarray(r["actor_query_vector"], dtype=np.float32)
            retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, r["task_id"], r["task_idx"], cfg["top_k"])
            require([n["id"] for n in nodes] == r["retrieved_ids"] and r["memory_injected"] == bool(retrieval.formatted_memory), f"{wk}: retrieval replay mismatch on {r['task_id']}")

        node_map = {n["id"]: n for n in store.nodes}
        tr_ok_by_ep = {i: bool(r["correct"]) for i, r in enumerate(info["train_rows"])}
        test_skill_pct, test_from_fail_pct = _skill_and_fail_pct(rows, node_map, tr_ok_by_ep)
        n = len(rows)
        tgc_hits = sum(int(bool(r["correct"])) for r in rows)
        goals: dict[str, list[bool]] = {}
        for r in rows:
            goals.setdefault(r["task_id"].rsplit("_", 1)[0], []).append(bool(r["correct"]))
        n_sc = len(goals)
        sgc_hits = sum(1 for g in goals.values() if all(g))
        pcs = [float(r["pair_cos_mean"]) for r in rows if r.get("pair_cos_mean") is not None]
        p70 = [float(r["pair_cos_ge70"]) for r in rows if r.get("pair_cos_ge70") is not None]
        arms.append({
            "arm": wk,
            "label": spec["label"],
            "pool": spec["pool"],
            "mode": spec["mode"],
            "seed": spec["seed"],
            "kept_count": mask_info["kept_count"],
            "dropped_count": mask_info["dropped_count"],
            "n_eval": n,
            "tgc_hits": tgc_hits,
            "tgc_pct": round(100.0 * tgc_hits / n, 2),
            "n_scenarios": n_sc,
            "sgc_hits": sgc_hits,
            "sgc_pct": round(100.0 * sgc_hits / n_sc, 2),
            "steps": round(sum(int(r["steps"]) for r in rows) / n, 2),
            "calls_eval_ep": round(sum(int(r["total_llm_calls"]) for r in rows) / n, 1),
            "eval_mtok": round(sum(int(r["total_tokens"]) for r in rows) / 1e6, 2),
            "pair_cos_mean": round(sum(pcs) / len(pcs), 3) if pcs else None,
            "pair_cos_ge70_pct": round(100.0 * sum(p70) / len(p70), 1) if p70 else None,
            "skill_pct": test_skill_pct,
            "from_fail_pct": test_from_fail_pct,
            "empty_steps": sum(int(r.get("empty_code_actions", 0)) for r in rows),
            "err_count": sum(1 for r in rows if r.get("error")),
            "mask_sha256": mask_info["mask_sha256"],
            "train_state_sha256": cfg["train_state_sha256"],
        })
        rows_by_arm[wk] = rows

    assert common is not None
    eval_ids = _select_eval_ids(common["split"], common["transport"] == "mock")
    aggregates: dict[str, Any] = {}
    for pool, prefix in (("mode_b", "exp3a_mb_rand_"), ("noprune", "exp3a_np_rand_")):
        r_arms = [a for a in arms if a["arm"].startswith(prefix)]
        if r_arms:
            tgcs = [a["tgc_pct"] for a in r_arms]
            sgcs = [a["sgc_pct"] for a in r_arms]
            aggregates[f"{pool}_random"] = {
                "n_seeds": len(r_arms),
                "tgc_mean": round(statistics.mean(tgcs), 2),
                "tgc_std": round(statistics.stdev(tgcs), 2) if len(tgcs) > 1 else 0.0,
                "sgc_mean": round(statistics.mean(sgcs), 2),
                "sgc_std": round(statistics.stdev(sgcs), 2) if len(sgcs) > 1 else 0.0,
            }

    contrasts: list[dict[str, Any]] = []
    ref_mb = _load_ref_arm(ref_test_tag, "v7_aw_ft_mode_b", eval_ids) if common["split"] == "test_normal" and common["transport"] != "mock" else None
    ref_np = _load_ref_arm(ref_test_tag, "v7_aw_ft_noprune", eval_ids) if common["split"] == "test_normal" and common["transport"] != "mock" else None
    if ref_mb is not None:
        h_ref = [int(bool(r["correct"])) for r in ref_mb]
        for wk in present:
            if not wk.startswith("exp3a_mb_"):
                continue
            h_cur = [int(bool(r["correct"])) for r in rows_by_arm[wk]]
            w, l, pval = _exact_mcnemar(h_ref, h_cur)
            lo, hi = _loso_delta_range(ref_mb, rows_by_arm[wk])
            contrasts.append({
                "a": "v7_aw_ft_mode_b (TAGE-Selected 125/73)",
                "b": wk,
                "delta_pp": round(100.0 * (sum(h_ref) - sum(h_cur)) / len(h_ref), 2),
                "wins": w,
                "losses": l,
                "mcnemar_p": round(pval, 6),
                "scenario_wtl": _scenario_wtl(ref_mb, rows_by_arm[wk]),
                "loso_delta_range_pp": [lo, hi],
            })
    if ref_np is not None:
        h_ref = [int(bool(r["correct"])) for r in ref_np]
        for wk in present:
            if not wk.startswith("exp3a_np_"):
                continue
            h_cur = [int(bool(r["correct"])) for r in rows_by_arm[wk]]
            w, l, pval = _exact_mcnemar(h_cur, h_ref)
            lo, hi = _loso_delta_range(rows_by_arm[wk], ref_np)
            contrasts.append({
                "a": wk,
                "b": "v7_aw_ft_noprune (Keep-All 185/0)",
                "delta_pp": round(100.0 * (sum(h_cur) - sum(h_ref)) / len(h_ref), 2),
                "wins": w,
                "losses": l,
                "mcnemar_p": round(pval, 6),
                "scenario_wtl": _scenario_wtl(rows_by_arm[wk], ref_np),
                "loso_delta_range_pp": [lo, hi],
            })

    lines = [
        f"# Experiment 3A: Same-Pool Snapshot Pruning (`{root.name}`, split=`{common['split']}`)",
        "",
        "| Arm | Pool | Kept / Dropped | TGC (SR) | SGC | `#Steps` | `#Calls` | `Mtok` | `pair_cos (>=0.7)` | `skill%` | `from_fail%` | `emp/err` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]
    if ref_mb is not None:
        h = sum(int(bool(r["correct"])) for r in ref_mb)
        g: dict[str, list[bool]] = {}
        for r in ref_mb:
            g.setdefault(r["task_id"].rsplit("_", 1)[0], []).append(bool(r["correct"]))
        sg = sum(1 for v in g.values() if all(v))
        st_m = sum(int(r["steps"]) for r in ref_mb) / len(ref_mb)
        lines.append(
            f"| `v7_aw_ft_mode_b` (ref: TAGE-Selected) | mode_b | 125 / 73 | **{h}/{len(ref_mb)} ({100*h/len(ref_mb):.2f}%)** | {sg}/{len(g)} ({100*sg/len(g):.2f}%) | {st_m:.2f} | {st_m:.1f} | - | - | - | - | 0/0 |"
        )
    if ref_np is not None:
        h = sum(int(bool(r["correct"])) for r in ref_np)
        g2: dict[str, list[bool]] = {}
        for r in ref_np:
            g2.setdefault(r["task_id"].rsplit("_", 1)[0], []).append(bool(r["correct"]))
        sg = sum(1 for v in g2.values() if all(v))
        st_m = sum(int(r["steps"]) for r in ref_np) / len(ref_np)
        lines.append(
            f"| `v7_aw_ft_noprune` (ref: Keep-All) | noprune | 185 / 0 | **{h}/{len(ref_np)} ({100*h/len(ref_np):.2f}%)** | {sg}/{len(g2)} ({100*sg/len(g2):.2f}%) | {st_m:.2f} | {st_m:.1f} | - | - | - | - | 0/0 |"
        )
    for a in arms:
        pc_s = f"{a['pair_cos_mean']:.3f} ({a['pair_cos_ge70_pct']:.1f}%)" if a["pair_cos_mean"] is not None else "-"
        sk_s = f"{a['skill_pct']:.1f}%" if a["skill_pct"] is not None else "-"
        ff_s = f"{a['from_fail_pct']:.1f}%" if a["from_fail_pct"] is not None else "-"
        lines.append(
            f"| `{a['arm']}` ({a['label']}) | {a['pool']} | {a['kept_count']} / {a['dropped_count']} "
            f"| **{a['tgc_hits']}/{a['n_eval']} ({a['tgc_pct']:.2f}%)** | {a['sgc_hits']}/{a['n_scenarios']} ({a['sgc_pct']:.2f}%) "
            f"| {a['steps']:.2f} | {a['calls_eval_ep']:.1f} | {a['eval_mtok']:.2f} | {pc_s} | {sk_s} | {ff_s} | {a['empty_steps']}/{a['err_count']} |"
        )
    if aggregates:
        lines.extend(["", "## Random Pruning Seed Aggregates", ""])
        for k, v in aggregates.items():
            lines.append(f"- `{k}` ({v['n_seeds']} seeds): TGC **{v['tgc_mean']:.2f}% ± {v['tgc_std']:.2f}%**, SGC {v['sgc_mean']:.2f}% ± {v['sgc_std']:.2f}%")
    if contrasts:
        lines.extend([
            "",
            "## Paired Contrasts (Exact McNemar & LOSO Δpp Range)",
            "",
            "| Contrast | Δpp | `+/−` | exact McNemar p | Scenario W/T/L | LOSO Δpp range |",
            "|---|---:|---|---:|---|---|",
        ])
        for c in contrasts:
            lo, hi = c["loso_delta_range_pp"]
            lines.append(
                f"| `{c['a']}` vs `{c['b']}` | {c['delta_pp']:+.2f} | +{c['wins']}/−{c['losses']} "
                f"| {c['mcnemar_p']:.6f} | {c['scenario_wtl']} | [{lo:+.2f}, {hi:+.2f}] |"
            )

    report = {"run_tag": root.name, "config": common, "arms": arms, "aggregates": aggregates, "contrasts": contrasts}
    return report, "\n".join(lines) + "\n"


def evaluate(args: argparse.Namespace) -> None:
    wk = args.worker
    spec = EXP3A_WORKERS[wk]
    is_mock = args.transport == "mock"
    eval_ids = _select_eval_ids(args.split, is_mock)
    src_dir = _resolve_src_dir(wk, args.ckpt_dir)
    info = _inspect_checkpoint(wk, src_dir, is_mock)
    _, _, mask_preview = read_memory_masked(wk, src_dir / "train", info["train_state_sha256"], info["train_n"], is_mock=is_mock)
    ep_max_steps = min(args.max_steps, 3) if is_mock else args.max_steps
    offset = int(info["train_n"])

    cfg = {
        "worker": wk,
        "arm": wk,
        "label": spec["label"],
        "pool": spec["pool"],
        "mode": spec["mode"],
        "seed": spec["seed"],
        "drop_n": spec["drop_n"],
        "split": args.split,
        "n_tasks": len(eval_ids),
        "order_sha256": c8.order_hash(eval_ids),
        "model": args.model,
        "embed_model": args.embed_model,
        "max_steps": ep_max_steps,
        "max_tokens": args.max_tokens,
        "overhead_max_tokens": args.overhead_max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "world_seed": aw.WORLD_SEED,
        "top_k": args.top_k,
        "transport": args.transport,
        "dev_policy": "frozen",
        "source_checkpoint_rel": info["source_checkpoint_rel"],
        "train_n": offset,
        "train_state_sha256": info["train_state_sha256"],
        "train_log_sha256": info["train_log_sha256"],
        "pool_total": mask_preview["pool_total"],
        "kept_count": mask_preview["kept_count"],
        "dropped_count": mask_preview["dropped_count"],
        "mask_sha256": mask_preview["mask_sha256"],
        "source_sha256": {
            Path(__file__).name: digest(Path(__file__)),
            Path(aw.__file__).name: digest(Path(aw.__file__)),
            Path(c8.__file__).name: digest(Path(c8.__file__)),
            Path(sys.modules[aw.TageLedger.__module__].__file__).name: digest(Path(sys.modules[aw.TageLedger.__module__].__file__)),
        },
    }

    folder = aw.RUNS_ROOT / args.run_tag / wk
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".worker.lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        aw._check_run_config(folder, cfg, any(p.name != ".worker.lock" for p in folder.iterdir()))
        log_path = folder / f"{wk}__r1.jsonl"
        rows = aw.load_existing_rows(log_path)
        _check_rows(rows, cfg, eval_ids)
        if len(rows) >= len(eval_ids):
            print(f"[{wk}] DONE (already complete) -> {folder}", flush=True)
            return

        print(
            f"[{wk}] exp3a split={args.split} pool={spec['pool']} keep={cfg['kept_count']}/{cfg['pool_total']} "
            f"drop={cfg['dropped_count']} resume={len(rows)}/{len(eval_ids)}",
            flush=True,
        )
        world_root = folder / "aw_worlds"
        transport = aw.make_tage_transport(args, bench="appworld")
        try:
            for i in range(len(rows), len(eval_ids)):
                tid = eval_ids[i]
                pos = offset + i
                transport.reset_embed_counter()
                store, ledger, mask_info = read_memory_masked(wk, src_dir / "train", cfg["train_state_sha256"], offset, is_mock=is_mock)
                require(mask_info["mask_sha256"] == cfg["mask_sha256"], "Mask drift detected")
                instruction = str(aw.Task.load(tid, load_ground_truth=False).instruction).strip()
                if is_mock:
                    q = _mock_query_vec(instruction, int(store.vecs.shape[1]))
                    embed_calls = 0
                else:
                    q = transport.embed_texts([instruction])[0]
                    embed_calls = transport.embed_calls
                require(np.isfinite(q).all() and len(q) == store.vecs.shape[1], "Invalid embedding")
                retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, tid, pos, cfg["top_k"])
                row, _ = aw._run_aw_episode(tid, pos, retrieval, transport, cfg["max_steps"], args.run_tag, wk, world_root)
                if row["error"] or row["status"] != "success":
                    raise RuntimeError(f"Exp3A error {tid}: {row['error']}")

                row.update(
                    split=args.split,
                    split_idx=i,
                    dev_policy="frozen",
                    train_state_sha256=cfg["train_state_sha256"],
                    mask_sha256=cfg["mask_sha256"],
                    kept_count=cfg["kept_count"],
                    dropped_count=cfg["dropped_count"],
                    max_tokens=cfg["max_tokens"],
                    max_steps=cfg["max_steps"],
                    embed_calls=embed_calls,
                    actor_query_vector=q.tolist(),
                    retrieved_ids=[n["id"] for n in nodes],
                    pair_cos_mean=retrieval.debug.get("pair_cos_mean"),
                    pair_cos_ge70=retrieval.debug.get("pair_cos_ge70"),
                    total_llm_calls=row["actor_llm_calls"],
                    total_tokens=row["actor_total_tokens"],
                    overhead_llm_calls=0,
                    extract_llm_calls=0,
                    tage_calls=0,
                    tage_updates={},
                    tage_anchor_added=False,
                    tage_n_anchors=len(ledger.anchor_rewards),
                    quarantined_id=None,
                    quarantine_reason="",
                )
                row["action_events"] = _compact_events(row["action_events"])
                rows.append(row)
                _check_rows(rows, cfg, eval_ids)
                require(c8.state_hash(src_dir / "train") == cfg["train_state_sha256"], "Unexpected train checkpoint mutation")
                aw.append_jsonl(log_path, row)
                if i == 0 or (i + 1) % 10 == 0 or (i + 1) == len(eval_ids):
                    print(f"[{wk}] eval {i+1}/{len(eval_ids)} {tid} ok={row['correct']} steps={row['steps']}", flush=True)
        finally:
            shutil.rmtree(world_root, ignore_errors=True)
            if hasattr(transport, "close"):
                transport.close()
    print(f"[{wk}] DONE -> {folder}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--ref-test-tag", default=DEFAULT_REF_TEST_TAG)
    parser.add_argument("--worker", choices=tuple(EXP3A_WORKERS))
    parser.add_argument("--ckpt-dir", default="")
    parser.add_argument("--split", choices=("test_normal", "dev"), default="test_normal")
    parser.add_argument("--transport", choices=("stdio", "mock", "direct"), default="stdio")
    parser.add_argument("--model", default="")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--max-tokens", type=int, default=c8.AW_MAX_TOKENS)
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--repeats", type=int, choices=(1,), default=1)
    parser.add_argument("--top-k", type=int, default=8)
    args = parser.parse_args()

    require(bool(re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", args.run_tag)), "Invalid tag")
    root = aw.RUNS_ROOT / args.run_tag
    if args.summarize_only:
        report, md = collect(root, ref_test_tag=args.ref_test_tag)
        if report["config"]["transport"] != "mock":
            jp = root / "v7_aw_exp3a_summary.json"
            mp = root / "v7_aw_exp3a_summary.md"
            tmp_j = jp.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp_j.replace(jp)
            tmp_m = mp.with_suffix(".md.tmp")
            tmp_m.write_text(md, encoding="utf-8")
            tmp_m.replace(mp)
            print(md, flush=True)
        else:
            print("Exp 3A checks passed with mock transport", flush=True)
        return

    if args.worker is None:
        parser.error("--worker is required unless --summarize-only is set")
    if args.transport == "mock" and not args.model:
        args.model = "mock-appworld"
    evaluate(args)


if __name__ == "__main__":
    main()
