#!/usr/bin/env python3
"""Module 1: Read-only frozen AppWorld test_normal=168 evaluator (0 retraining).

Mounts five existing arms without modifying any checkpoint or protected C8 file:
  - v7_aw_ft_base     : No-Memory baseline
  - v7_aw_ft_noprune  : Flat-NoPrune (train=90 checkpoint)
  - v7_aw_ft_openloop : OpenLoop-Prune (train=90 checkpoint)
  - v7_aw_ft_mode_a   : TAGE Mode A, C8=0.0 (train=90 checkpoint)
  - v7_aw_ft_mode_b   : TAGE Mode B, C8=0.0 (train=90 checkpoint)
"""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
from math import comb
from pathlib import Path
import re
import shutil
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

import appworld_c8 as c8
import run_v7_appworld as aw

FROZEN_TEST_WORKERS: dict[str, dict[str, Any]] = {
    "v7_aw_ft_base": {
        "label": "Base (No-Memory)",
        "use_memory": False,
        "default_src": None,
    },
    "v7_aw_ft_noprune": {
        "label": "Flat-NoPrune",
        "use_memory": True,
        "default_src": "colab_v7_aw_frozen_baselines_20261220_r1/v7_aw_fb_noprune",
    },
    "v7_aw_ft_openloop": {
        "label": "OpenLoop-Prune",
        "use_memory": True,
        "default_src": "colab_v7_aw_frozen_baselines_20261220_r1/v7_aw_fb_openloop",
    },
    "v7_aw_ft_mode_a": {
        "label": "TAGE Mode A (0.0)",
        "use_memory": True,
        "default_src": "colab_v7_aw_c8_train_dev_20261220_r1/v7_aw_c8_000",
    },
    "v7_aw_ft_mode_b": {
        "label": "TAGE Mode B (0.0)",
        "use_memory": True,
        "default_src": "colab_v7_aw_frozen_baselines_20261220_r1/v7_aw_fb_mode_b",
    },
}


def require(ok: bool, msg: str) -> None:
    if not ok:
        raise ValueError(msg)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _select_test_normal_ids(is_mock: bool) -> list[str]:
    tr_ids = aw._select_aw_task_ids("train")
    dv_ids = aw._select_aw_task_ids("dev")
    tn_ids = aw._select_aw_task_ids("test_normal")
    groups = Counter(t.rsplit("_", 1)[0] for t in tn_ids)
    require(
        len(tn_ids) == 168 and len(set(tn_ids)) == 168 and set(groups.values()) == {3},
        f"Expected 168 unique test_normal tasks in 56 triples, got n={len(tn_ids)} sc={len(groups)}",
    )
    tr_sc = {t.rsplit("_", 1)[0] for t in tr_ids}
    dv_sc = {t.rsplit("_", 1)[0] for t in dv_ids}
    require(not (set(groups) & tr_sc), "test_normal overlaps train scenarios")
    require(not (set(groups) & dv_sc), "test_normal overlaps dev scenarios")
    return tn_ids[:3] if is_mock else tn_ids


def _resolve_src_dir(worker: str, ckpt_dir_override: str = "") -> Path | None:
    spec = FROZEN_TEST_WORKERS[worker]
    if not spec["use_memory"]:
        return None
    if ckpt_dir_override:
        return Path(ckpt_dir_override).resolve()
    assert spec["default_src"] is not None
    return aw.RUNS_ROOT / str(spec["default_src"])


def _inspect_checkpoint(worker: str, src_dir: Path | None, is_mock: bool) -> dict[str, Any]:
    spec = FROZEN_TEST_WORKERS[worker]
    if not spec["use_memory"]:
        return {
            "source_checkpoint_rel": None,
            "train_n": 0,
            "train_state_sha256": None,
            "train_log_sha256": None,
            "train_rows": None,
            "dev_dir": None,
        }
    assert src_dir is not None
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
    fdev_cfg_path = src_dir / "frozen_dev" / "run_config.json"
    if fdev_cfg_path.is_file():
        fdev_cfg = json.loads(fdev_cfg_path.read_text(encoding="utf-8"))
        require(fdev_cfg.get("train_state_sha256") == cur_sha, f"{worker}: train state disagrees with frozen_dev config")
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
        "dev_dir": src_dir / "frozen_dev",
    }


def read_memory(train_dir: Path, expected_sha: str, expected_episodes: int) -> tuple[SimpleNamespace, aw.TageLedger]:
    require(c8.state_hash(train_dir) == expected_sha, "Training state changed")
    ledger = aw.TageLedger.load(train_dir / "tage_ledger.json")
    meta = json.loads((train_dir / "flat_store/flat_store.json").read_text(encoding="utf-8"))
    with np.load(train_dir / "flat_store/flat_vecs.npz", allow_pickle=False) as f:
        vectors = f["vecs"]
    vectors.flags.writeable = False
    require(
        meta["episode_count"] == ledger.episode_count == expected_episodes
        and len(meta["nodes"]) == len(vectors)
        and {x["id"] for x in meta["nodes"]} == set(ledger.entries),
        "Inconsistent frozen memory checkpoint",
    )
    return SimpleNamespace(nodes=meta["nodes"], vecs=vectors), ledger


def _mock_query_vec(instruction: str, dim: int) -> np.ndarray:
    seed = int(hashlib.sha256(instruction.encode("utf-8")).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    v = rng.randn(dim).astype(np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else v


def _check_rows(rows: list[dict[str, Any]], cfg: dict[str, Any], test_ids: list[str]) -> None:
    require([r["task_id"] for r in rows] == test_ids[: len(rows)], "Missing, repeated, or reordered test_normal task")
    use_mem = bool(cfg["use_memory"])
    offset = int(cfg["train_n"])
    for i, r in enumerate(rows):
        require(
            r["arm"] == cfg["worker"]
            and r["split"] == "test_normal"
            and r["split_idx"] == i
            and r["task_idx"] == offset + i
            and r["status"] == "success"
            and not r["error"]
            and r["model"] == cfg["model"]
            and r["max_steps"] == cfg["max_steps"]
            and r["max_tokens"] == cfg["max_tokens"]
            and r["dev_policy"] == "frozen"
            and r["train_state_sha256"] == cfg["train_state_sha256"]
            and r["correct"] == (r["fail_count"] == 0)
            and r["pass_count"] + r["fail_count"] > 0
            and 0 < r["steps"] == len(r["action_events"]) == r["actor_llm_calls"] == r["total_llm_calls"] <= cfg["max_steps"]
            and r["total_tokens"] == r["actor_input_tokens"] + r["actor_output_tokens"]
            and r["overhead_llm_calls"] == r["extract_llm_calls"] == r["tage_calls"] == 0
            and not r["tage_updates"]
            and not r["tage_anchor_added"]
            and not r["quarantined_id"],
            f"{cfg['worker']}: invalid frozen test row {i}",
        )
        if use_mem:
            require(r["embed_calls"] in (0, 1) and len(r["actor_query_vector"] or []) > 0, f"{cfg['worker']}: missing query vec row {i}")
            if cfg["transport"] != "mock":
                require(r["embed_calls"] == 1, f"{cfg['worker']}: expected 1 embed call row {i}")
        else:
            require(r["embed_calls"] == 0 and not r["memory_injected"] and r["retrieved_ids"] == [], f"{cfg['worker']}: base row {i} must not use memory")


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


def _skill_and_fail_pct(eval_rows: list[dict[str, Any]], node_map: dict[str, dict[str, Any]], tr_ok_by_ep: dict[int, bool]) -> tuple[float | None, float | None]:
    ret_ids = [nid for r in eval_rows for nid in (r.get("retrieved_ids") or [])]
    if not ret_ids:
        return None, None
    sk = sum(1 for nid in ret_ids if node_map[nid]["type"] == "skill")
    ff = sum(1 for nid in ret_ids if not tr_ok_by_ep.get(int(node_map[nid]["created_ep"]), True))
    return round(100.0 * sk / len(ret_ids), 1), round(100.0 * ff / len(ret_ids), 1)


def collect(root: Path, ckpt_overrides: dict[str, str] | None = None) -> tuple[dict[str, Any], str]:
    ignore_keys = {"worker", "arm", "label", "use_memory", "source_checkpoint_rel", "train_n", "train_state_sha256", "train_log_sha256"}
    common: dict[str, Any] | None = None
    arms: list[dict[str, Any]] = []
    rows_by_arm: dict[str, list[dict[str, Any]]] = {}

    for wk, spec in FROZEN_TEST_WORKERS.items():
        folder = root / wk
        cfg = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
        is_mock = cfg["transport"] == "mock"
        test_ids = _select_test_normal_ids(is_mock)
        require(cfg["worker"] == wk and cfg["n_tasks"] == len(test_ids) and cfg["order_sha256"] == c8.order_hash(test_ids), f"{wk}: config mismatch")
        shared = {k: v for k, v in cfg.items() if k not in ignore_keys}
        if common is None:
            common = shared
        require(shared == common, f"{wk}: unequal settings vs peers")
        rows = aw.load_existing_rows(folder / f"{wk}__r1.jsonl")
        require(len(rows) == len(test_ids), f"{wk}: incomplete test_normal ({len(rows)}/{len(test_ids)})")
        _check_rows(rows, cfg, test_ids)

        override = (ckpt_overrides or {}).get(wk, "")
        src_dir = _resolve_src_dir(wk, override)
        active_nodes = 0
        quar_total = quar_fk = quar_idle = quar_sk = quar_mk = 0
        train_calls_ep = 0.0
        train_tgc_hits = 0
        train_n = 0
        dev_skill_pct: float | None = None
        test_skill_pct: float | None = None
        test_from_fail_pct: float | None = None

        if spec["use_memory"]:
            assert src_dir is not None
            info = _inspect_checkpoint(wk, src_dir, is_mock)
            require(info["train_state_sha256"] == cfg["train_state_sha256"], f"{wk}: train state changed since test")
            store, ledger = read_memory(src_dir / "train", cfg["train_state_sha256"], info["train_n"])
            for r in rows:
                q = np.asarray(r["actor_query_vector"], dtype=np.float32)
                retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, r["task_id"], r["task_idx"], cfg["top_k"])
                require([n["id"] for n in nodes] == r["retrieved_ids"] and r["memory_injected"] == bool(retrieval.formatted_memory), f"{wk}: retrieval replay mismatch on {r['task_id']}")
            tr_rows = info["train_rows"]
            train_n = len(tr_rows)
            train_tgc_hits = sum(int(bool(r["correct"])) for r in tr_rows)
            train_calls_ep = sum(int(r["total_llm_calls"]) for r in tr_rows) / train_n
            active_nodes = sum(1 for e in ledger.entries.values() if e["status"] == "active")
            quar_total = len(ledger.quarantine_log)
            quar_fk = sum(1 for q in ledger.quarantine_log if q["reason"] == "fast_kill")
            quar_idle = quar_total - quar_fk
            quar_sk = sum(1 for q in ledger.quarantine_log if q["type"] == "skill")
            quar_mk = quar_total - quar_sk
            node_map = {n["id"]: n for n in store.nodes}
            tr_ok_by_ep = {i: bool(r["correct"]) for i, r in enumerate(tr_rows)}
            test_skill_pct, test_from_fail_pct = _skill_and_fail_pct(rows, node_map, tr_ok_by_ep)
            dev_dir = info["dev_dir"]
            if dev_dir is not None and dev_dir.is_dir():
                d_logs = sorted(dev_dir.glob("*__r1.jsonl"))
                if len(d_logs) == 1:
                    d_rows = aw.load_existing_rows(d_logs[0])
                    if d_rows and all("retrieved_ids" in dr for dr in d_rows):
                        dev_skill_pct, _ = _skill_and_fail_pct(d_rows, node_map, tr_ok_by_ep)

        n = len(rows)
        tgc_hits = sum(int(bool(r["correct"])) for r in rows)
        goals: dict[str, list[bool]] = {}
        for r in rows:
            goals.setdefault(r["task_id"].rsplit("_", 1)[0], []).append(bool(r["correct"]))
        require(all(len(g) == 3 for g in goals.values()), f"{wk}: incomplete scenario")
        n_sc = len(goals)
        sgc_hits = sum(1 for g in goals.values() if all(g))
        pcs = [float(r["pair_cos_mean"]) for r in rows if r.get("pair_cos_mean") is not None]
        p70 = [float(r["pair_cos_ge70"]) for r in rows if r.get("pair_cos_ge70") is not None]
        arms.append({
            "arm": wk,
            "label": spec["label"],
            "n_test": n,
            "tgc_hits": tgc_hits,
            "tgc_pct": round(100.0 * tgc_hits / n, 2),
            "n_scenarios": n_sc,
            "sgc_hits": sgc_hits,
            "sgc_pct": round(100.0 * sgc_hits / n_sc, 2),
            "steps": round(sum(int(r["steps"]) for r in rows) / n, 2),
            "train_n": train_n,
            "train_tgc_hits": train_tgc_hits,
            "calls_train_ep": round(train_calls_ep, 1),
            "calls_test_ep": round(sum(int(r["total_llm_calls"]) for r in rows) / n, 1),
            "test_mtok": round(sum(int(r["total_tokens"]) for r in rows) / 1e6, 2),
            "pair_cos_mean": round(sum(pcs) / len(pcs), 3) if pcs else None,
            "pair_cos_ge70_pct": round(100.0 * sum(p70) / len(p70), 1) if p70 else None,
            "active_nodes": active_nodes,
            "quar_total": quar_total,
            "quar_fk": quar_fk,
            "quar_idle": quar_idle,
            "quar_sk": quar_sk,
            "quar_mk": quar_mk,
            "dev_skill_pct": dev_skill_pct,
            "test_skill_pct": test_skill_pct,
            "test_from_fail_pct": test_from_fail_pct,
            "empty_steps": sum(int(r.get("empty_code_actions", 0)) for r in rows),
            "err_count": sum(1 for r in rows if r.get("error")),
            "train_state_sha256": cfg["train_state_sha256"],
        })
        rows_by_arm[wk] = rows

    assert common is not None
    contrasts: list[dict[str, Any]] = []
    for a_wk, targets in (
        ("v7_aw_ft_mode_a", ("v7_aw_ft_base", "v7_aw_ft_noprune", "v7_aw_ft_openloop")),
        ("v7_aw_ft_mode_b", ("v7_aw_ft_base", "v7_aw_ft_noprune", "v7_aw_ft_openloop", "v7_aw_ft_mode_a")),
    ):
        ha = [int(bool(r["correct"])) for r in rows_by_arm[a_wk]]
        for b_wk in targets:
            hb = [int(bool(r["correct"])) for r in rows_by_arm[b_wk]]
            w, l, pval = _exact_mcnemar(ha, hb)
            lo, hi = _loso_delta_range(rows_by_arm[a_wk], rows_by_arm[b_wk])
            contrasts.append({
                "a": a_wk,
                "b": b_wk,
                "delta_pp": round(100.0 * (sum(ha) - sum(hb)) / len(ha), 2),
                "wins": w,
                "losses": l,
                "mcnemar_p": round(pval, 6),
                "scenario_wtl": _scenario_wtl(rows_by_arm[a_wk], rows_by_arm[b_wk]),
                "loso_delta_range_pp": [lo, hi],
            })

    lines = [
        f"# AppWorld Frozen `test_normal` Summary (`{root.name}`)",
        "",
        "| Arm | TGC (SR) | SGC (scenarios) | `#Steps` | `#Calls (tr/te)` | `test_Mtok` | `pair_cos (>=0.7)` | `active` | `quar (fk/idle; sk/mk)` | `dev_skill%` | `test_skill%` | `from_fail%` | `emp/err` |",
        "|---|---:|---:|---:|---:|---:|---|---:|---|---:|---:|---:|---:|",
    ]
    for a in arms:
        pc_s = f"{a['pair_cos_mean']:.3f} ({a['pair_cos_ge70_pct']:.1f}%)" if a["pair_cos_mean"] is not None else "-"
        act_s = str(a["active_nodes"]) if a["train_n"] else "-"
        q_s = f"{a['quar_total']} ({a['quar_fk']}/{a['quar_idle']}; {a['quar_sk']}/{a['quar_mk']})" if a["train_n"] else "-"
        ds_s = f"{a['dev_skill_pct']:.1f}%" if a["dev_skill_pct"] is not None else "-"
        ts_s = f"{a['test_skill_pct']:.1f}%" if a["test_skill_pct"] is not None else "-"
        ff_s = f"{a['test_from_fail_pct']:.1f}%" if a["test_from_fail_pct"] is not None else "-"
        lines.append(
            f"| `{a['arm']}` ({a['label']}) | **{a['tgc_hits']}/{a['n_test']} ({a['tgc_pct']:.2f}%)** "
            f"| {a['sgc_hits']}/{a['n_scenarios']} ({a['sgc_pct']:.2f}%) | {a['steps']:.2f} "
            f"| {a['calls_train_ep']:.1f}/{a['calls_test_ep']:.1f} | {a['test_mtok']:.2f} "
            f"| {pc_s} | {act_s} | {q_s} | {ds_s} | {ts_s} | {ff_s} | {a['empty_steps']}/{a['err_count']} |"
        )
    lines.extend([
        "",
        "## Paired Contrasts (Exact McNemar & Leave-One-Scenario-Out Δpp Range)",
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

    report = {"run_tag": root.name, "config": common, "arms": arms, "contrasts": contrasts}
    return report, "\n".join(lines) + "\n"


def evaluate(args: argparse.Namespace) -> None:
    wk = args.worker
    spec = FROZEN_TEST_WORKERS[wk]
    is_mock = args.transport == "mock"
    test_ids = _select_test_normal_ids(is_mock)
    src_dir = _resolve_src_dir(wk, args.ckpt_dir)
    info = _inspect_checkpoint(wk, src_dir, is_mock)
    ep_max_steps = min(args.max_steps, 3) if is_mock else args.max_steps
    offset = int(info["train_n"])

    cfg = {
        "worker": wk,
        "arm": wk,
        "label": spec["label"],
        "use_memory": bool(spec["use_memory"]),
        "split": "test_normal",
        "n_tasks": len(test_ids),
        "order_sha256": c8.order_hash(test_ids),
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
        _check_rows(rows, cfg, test_ids)
        if len(rows) >= len(test_ids):
            print(f"[{wk}] DONE (already complete) -> {folder}", flush=True)
            return

        print(f"[{wk}] frozen test_normal resume={len(rows)}/{len(test_ids)} use_mem={spec['use_memory']} train_n={offset}", flush=True)
        world_root = folder / "aw_worlds"
        transport = aw.make_tage_transport(args, bench="appworld")
        try:
            for i in range(len(rows), len(test_ids)):
                tid = test_ids[i]
                pos = offset + i
                transport.reset_embed_counter()
                if spec["use_memory"]:
                    assert src_dir is not None
                    store, ledger = read_memory(src_dir / "train", cfg["train_state_sha256"], offset)
                    instruction = str(aw.Task.load(tid, load_ground_truth=False).instruction).strip()
                    if is_mock:
                        q = _mock_query_vec(instruction, int(store.vecs.shape[1]))
                        embed_calls = 0
                    else:
                        q = transport.embed_texts([instruction])[0]
                        embed_calls = transport.embed_calls
                    require(np.isfinite(q).all() and len(q) == store.vecs.shape[1], "Invalid test_normal embedding")
                    retrieval, nodes = aw._retrieve_active(store, ledger, q, wk, tid, pos, cfg["top_k"])
                    q_list: list[float] | None = q.tolist()
                    n_anchors = len(ledger.anchor_rewards)
                else:
                    retrieval = aw.RetrievalResult(
                        arm=wk,
                        task_id=tid,
                        task_idx=pos,
                        formatted_memory="",
                        inject_mode="none",
                        debug={"reason": "no_memory", "memory_chars": 0, "pair_cos_mean": None, "pair_cos_ge70": None},
                    )
                    nodes = []
                    q_list = None
                    n_anchors = 0
                    embed_calls = 0

                row, _ = aw._run_aw_episode(tid, pos, retrieval, transport, cfg["max_steps"], args.run_tag, wk, world_root)
                if row["error"] or row["status"] != "success":
                    raise RuntimeError(f"Test error {tid}: {row['error']}")

                row.update(
                    split="test_normal",
                    split_idx=i,
                    dev_policy="frozen",
                    train_state_sha256=cfg["train_state_sha256"],
                    max_tokens=cfg["max_tokens"],
                    max_steps=cfg["max_steps"],
                    embed_calls=embed_calls,
                    actor_query_vector=q_list,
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
                    tage_n_anchors=n_anchors,
                    quarantined_id=None,
                    quarantine_reason="",
                )
                row["action_events"] = _compact_events(row["action_events"])
                rows.append(row)
                _check_rows(rows, cfg, test_ids)
                if spec["use_memory"]:
                    assert src_dir is not None
                    require(c8.state_hash(src_dir / "train") == cfg["train_state_sha256"], "Unexpected train checkpoint mutation")
                aw.append_jsonl(log_path, row)
                if i == 0 or (i + 1) % 10 == 0 or (i + 1) == len(test_ids):
                    print(f"[{wk}] test {i+1}/{len(test_ids)} {tid} ok={row['correct']} steps={row['steps']}", flush=True)
        finally:
            shutil.rmtree(world_root, ignore_errors=True)
            if hasattr(transport, "close"):
                transport.close()
    print(f"[{wk}] DONE -> {folder}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--worker", choices=tuple(FROZEN_TEST_WORKERS))
    parser.add_argument("--ckpt-dir", default="", help="Optional override checkpoint dir for offline tests")
    parser.add_argument("--split", choices=("test_normal",), default="test_normal")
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
        report, md = collect(root)
        if report["config"]["transport"] != "mock":
            jp = root / "v7_aw_frozen_test_summary.json"
            mp = root / "v7_aw_frozen_test_summary.md"
            tmp_j = jp.with_suffix(".json.tmp")
            tmp_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            tmp_j.replace(jp)
            tmp_m = mp.with_suffix(".md.tmp")
            tmp_m.write_text(md, encoding="utf-8")
            tmp_m.replace(mp)
            print(md, flush=True)
        else:
            print("Frozen test_normal checks passed with mock transport", flush=True)
        return

    if args.worker is None:
        parser.error("--worker is required unless --summarize-only is set")
    if args.transport == "mock" and not args.model:
        args.model = "mock-appworld"
    evaluate(args)


if __name__ == "__main__":
    main()
