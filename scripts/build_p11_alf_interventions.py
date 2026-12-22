#!/usr/bin/env python3
"""P1-1 Offline Prep: Verify Skill H/R evidence, build 2x2 override maps, and verify retrieval/prompt invariants.

Zero LLM calls. Strictly read-only on Exp3B Mode B S6 and P0-1 artifacts.
Writes 8 offline files into /root/ww/hyperskill_probes/runs/<run_tag>/:
  - config.json
  - intervention_manifest.json
  - original_skill_evidence.json
  - override_map_A.json, override_map_B.json, override_map_C.json, override_map_D.json
  - retrieval_invariance.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, "/root/ww/skill_evolution")
sys.path.insert(0, "/root/ww/hyperskill_probes")
sys.path.insert(0, "/root/ww/HyperSkill")

from skill_evolution.alfworld_tasks import DATA_ROOT

os.environ.update(
    ALFWORLD_DATA=str(DATA_ROOT),
    CUDA_VISIBLE_DEVICES="",
    EMBEDDING_DEVICE="cpu",
    EMBEDDING_MODEL_PATH="/root/ww/models/paraphrase-multilingual-MiniLM-L12-v2",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HYPERSKILL_DOMAIN="general",
)

from causal_retriever import CausalHyperSkillRetriever, DEFAULT_RUN_DIR, _format_memory
from p11_alf_core import (
    ALL_HEAT_TASK_IDS,
    BALANCED_SCHEDULE,
    MAIN_INTERVENTION_TASK_IDS,
    NEG_CONTROL_TASK_ID,
    NEUTRAL_H_CONTENT,
    NEUTRAL_H_NAME,
    REPEAT_SEEDS,
    SKILL_H_ID,
    SKILL_H_SOURCE,
    SKILL_R_ID,
    SKILL_R_SOURCE,
    UNTOUCHED_OTHER_G2_IDS,
    apply_p11_override,
    build_2x2_override_maps,
    check_neutral_text_hygiene,
    parse_heat_episode_strict,
    sha256_json,
    sha256_text,
)
from run_v5_alf_online import ALF_M12_QUERY_CACHE, ALF_Q3_CACHE, OnlineFlatStore, _l2_normalize
from run_v6_p1_alf import _retrieve_active
from run_v6_p2_exp3b import state_hash
from skill_evolution.adapters.alfworld import ACTOR_INSTRUCTIONS, open_game, reset_game
from skill_evolution.adapters.scienceworld_exec import wrap_memory_guidance
from skill_evolution.alfworld_tasks import ALFWorldTask
from tage_core import TageLedger

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
DEFAULT_SRC_EXP3B = str(RUNS_ROOT / "colab_v6_p2_exp3b_20261221_r1" / "exp3b_mode_b")
DEFAULT_SRC_P01 = str(RUNS_ROOT / "p01_alf_evidence_grounded_20261222_r1")
EXPECTED_STATE_SHA = "42493792b1b90b1d873a1c8a182b93078c76448b8d00d34944711dacc4da9539"
EXPECTED_SPLIT_SHA = "44d79f6a4aa448cebd2b82ed7d8098e07838ea7050a67267ca798486d66cab14"


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description="P1-1 offline intervention builder & invariance verifier")
    parser.add_argument("--worker", default="p11_prep")
    parser.add_argument("--src-exp3b-dir", default=DEFAULT_SRC_EXP3B)
    parser.add_argument("--src-p01-dir", default=DEFAULT_SRC_P01)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--disable-thinking", action="store_true")
    parser.add_argument("--q3-cache", default=str(ALF_Q3_CACHE))
    parser.add_argument("--m12-query-cache", default=str(ALF_M12_QUERY_CACHE))
    parser.add_argument("--transport", default="mock")
    parser.add_argument("--model", default="Qwen/Qwen4-35B-A3B-FP8")
    parser.add_argument("--embed-model", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--base-url", default="")
    parser.add_argument("--overhead-max-tokens", type=int, default=1024)
    args = parser.parse_args()

    src_dir = Path(args.src_exp3b_dir)
    p01_dir = Path(args.src_p01_dir)
    out_dir = RUNS_ROOT / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    pre_sha = state_hash(src_dir, "tage")
    if pre_sha != EXPECTED_STATE_SHA:
        raise RuntimeError(f"Exp3B snapshot SHA mismatch: expected={EXPECTED_STATE_SHA} got={pre_sha}")
    manifest_src = json.loads((src_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if manifest_src["split_sha256"] != EXPECTED_SPLIT_SHA:
        raise RuntimeError(f"Split SHA mismatch: {manifest_src['split_sha256']}")

    store_data = json.loads((src_dir / "flat_store" / "flat_store.json").read_text(encoding="utf-8"))
    node_map = {str(n["id"]): n for n in store_data["nodes"]}
    ledger = TageLedger.load(src_dir / "tage_ledger.json")
    g2_map = json.loads((p01_dir / "override_map_g2.json").read_text(encoding="utf-8"))
    audit_by_id = {str(r["skill_id"]): r for r in _load_jsonl(p01_dir / "audit_records.jsonl")}

    if SKILL_H_ID not in node_map or SKILL_R_ID not in node_map:
        raise RuntimeError("Missing Skill H or Skill R in Exp3B flat_store")
    if SKILL_R_ID not in g2_map:
        raise RuntimeError("Missing Skill R in P0-1 override_map_g2.json")
    if SKILL_H_ID in g2_map:
        raise RuntimeError("Unexpected: Skill H found in P0-1 override_map_g2.json")

    train_by_id: dict[str, dict[str, Any]] = {}
    for tf in sorted(src_dir.glob("train_stage*__exp3b_mode_b.jsonl")):
        for r in _load_jsonl(tf):
            train_by_id[str(r["task_id"])] = r

    # Verify source evidence of Skill H and Skill R.
    skill_evidence: dict[str, Any] = {}
    for label, sid, expected_src in (("Skill_H", SKILL_H_ID, SKILL_H_SOURCE), ("Skill_R", SKILL_R_ID, SKILL_R_SOURCE)):
        nd = node_map[sid]
        ent = ledger.entries[sid]
        ar = audit_by_id.get(sid) or {}
        if str(nd.get("source_task_id")) != expected_src:
            raise RuntimeError(f"{label} source mismatch: {nd.get('source_task_id')} != {expected_src}")
        tr = train_by_id[expected_src]
        strict_tr = parse_heat_episode_strict(tr.get("action_events") or [], correct=bool(tr["correct"]))
        skill_evidence[label] = {
            "skill_id": sid,
            "name": nd["name"],
            "type": nd["type"],
            "source_task_id": expected_src,
            "source_correct": bool(tr["correct"]),
            "source_steps": int(tr["steps"]),
            "ledger_status": ent["status"],
            "ledger_u": round(float(ent["u"]), 6),
            "created_ep_store": int(nd["created_ep"]),
            "created_ep_ledger": int(ent["created_ep"]),
            "original_content": nd["content"],
            "original_content_chars": len(nd["content"]),
            "p01_g2_revised_content": g2_map.get(sid),
            "p01_audit_status": ar.get("evidence_status"),
            "p01_audit_stance": ar.get("stance"),
            "p01_supporting_step_ids": ar.get("supporting_step_ids"),
            "p01_contradicting_step_ids": ar.get("contradicting_step_ids"),
            "p01_recovery_step_ids": ar.get("recovery_step_ids"),
            "strict_source_heat_parse": {k: v for k, v in strict_tr.items() if k != "state_events"},
            "source_trajectory_events": tr.get("action_events") or [],
        }

    # Build & verify 2x2 override maps.
    frozen_g2_r = str(g2_map[SKILL_R_ID])
    maps_2x2 = build_2x2_override_maps(frozen_g2_r)
    for grp, mp in maps_2x2.items():
        _write_json(out_dir / f"override_map_{grp}.json", mp)
        for bad_id in UNTOUCHED_OTHER_G2_IDS:
            if bad_id in mp:
                raise AssertionError(f"Group {grp} must NOT modify {bad_id}!")
    if set(maps_2x2["B"].keys()) != {SKILL_R_ID}:
        raise AssertionError("Group B must override ONLY Skill R!")

    hygiene_errs = check_neutral_text_hygiene(NEUTRAL_H_NAME, NEUTRAL_H_CONTENT)
    if hygiene_errs:
        raise RuntimeError(f"Neutral placeholder failed hygiene: {hygiene_errs}")

    # Replay all 6 S6 Heat tasks strictly read-only to verify Top-8 retrieval & neg-control prompt SHA-256.
    g0_rows = _load_jsonl(src_dir / "eval_after_stage6__exp3b_mode_b.jsonl")
    g0_by = {str(r["task_id"]): r for r in g0_rows}
    g2_rows = _load_jsonl(p01_dir / "p01_g2_evidence" / "p01_g2_evidence__r1.jsonl")
    g2_by = {str(r["task_id"]): r for r in g2_rows}

    base_ret = CausalHyperSkillRetriever(run_dir=DEFAULT_RUN_DIR)
    raw_tasks = {str(t["task_id"]): t for t in base_ret.select_tasks("full134")}
    m12_q_texts = [str(x) for x in np.load(args.m12_query_cache, allow_pickle=False)["texts"].tolist()]
    q3_q_vecs = _l2_normalize(np.asarray(np.load(args.q3_cache, allow_pickle=False)["q_vecs"], dtype=np.float32))

    flat_store = OnlineFlatStore(
        src_dir / "flat_store",
        embed_fn=lambda _t: (_ for _ in ()).throw(AssertionError("Embedding calls forbidden!")),
        dedup_threshold=0.90,
        top_k=args.top_k,
    )
    if flat_store.vecs.size > 0:
        flat_store.vecs.flags.writeable = False

    heat_task_checks: list[dict[str, Any]] = []
    hist_heat_summary: list[dict[str, Any]] = []
    for tid in ALL_HEAT_TASK_IDS:
        ref = g0_by[tid]
        r2 = g2_by[tid]
        te = raw_tasks[tid]
        tidx = int(te["task_idx"])
        q = str(te.get("instruction") or "").strip()
        if m12_q_texts[tidx].strip() != q:
            raise RuntimeError(f"Q3 query cache mismatch on {tid}")

        base_res, chosen_nodes, _ = _retrieve_active(
            flat_store, ledger.is_active, q3_q_vecs[tidx], "p11_prep", tid, tidx, top_k=args.top_k
        )
        orig_sk_ids = [x["id"] for x in base_res.debug["skills_meta"]]
        orig_mk_ids = [x["id"] for x in base_res.debug["mistakes_meta"]]
        ref_sk_ids = [x["id"] for x in ref["retrieval_debug"]["skills_meta"]]
        ref_mk_ids = [x["id"] for x in ref["retrieval_debug"]["mistakes_meta"]]
        if orig_sk_ids != ref_sk_ids or orig_mk_ids != ref_mk_ids:
            raise RuntimeError(f"Retrieval mismatch on {tid}: {orig_sk_ids+orig_mk_ids} != {ref_sk_ids+ref_mk_ids}")

        # Open real ALFWorld initial state to verify exact Step-1 Actor Prompt SHA-256 across A/B/C/D.
        task_obj = ALFWorldTask(
            task_id=te["task_id"],
            family=te["family"],
            game_path=Path(te["game_path"]),
            game_sha256=te["game_sha256"],
        )
        with open_game(task_obj, args.max_steps) as env:
            initial = reset_game(env, task_obj)
            base_prompt = (
                f"{ACTOR_INSTRUCTIONS}\n\n"
                f"Goal: {initial.instruction}\n\n"
                f"Initial observation:\n{initial.observation}"
            )

        chosen_sk = [n for n in chosen_nodes if n.get("type") == "skill"]
        chosen_mk = [n for n in chosen_nodes if n.get("type") == "mistake"]
        all_ids = orig_sk_ids + orig_mk_ids
        has_h = SKILL_H_ID in all_ids
        has_r = SKILL_R_ID in all_ids
        is_neg = (tid == NEG_CONTROL_TASK_ID)
        if is_neg and (has_h or not has_r):
            raise RuntimeError(f"Negative control invariant violated on {tid}: has_H={has_h} has_R={has_r}")
        if (not is_neg) and (not has_h or not has_r):
            raise RuntimeError(f"Main task invariant violated on {tid}: has_H={has_h} has_R={has_r}")

        grp_info: dict[str, Any] = {}
        for grp in ("A", "B", "C", "D"):
            ov_sk, ov_mk, ov_ids, ov_pos = apply_p11_override(chosen_sk, chosen_mk, maps_2x2[grp])
            fmt_mem = _format_memory([], ov_sk, ov_mk)
            step1_prompt = f"{base_prompt}\n\n{wrap_memory_guidance(fmt_mem)}\n\nAction 1/{args.max_steps}:"
            grp_info[grp] = {
                "ids_exact_match": ([n["id"] for n in ov_sk] == orig_sk_ids and [n["id"] for n in ov_mk] == orig_mk_ids),
                "overridden_ids": ov_ids,
                "overridden_positions": ov_pos,
                "memory_chars": len(fmt_mem),
                "step1_prompt_sha256": sha256_text(step1_prompt),
            }
        if grp_info["A"]["memory_chars"] != int(ref["retrieval_debug"]["memory_chars"]):
            raise RuntimeError(f"Group A memory_chars mismatch on {tid}")
        if is_neg:
            if grp_info["A"]["step1_prompt_sha256"] != grp_info["C"]["step1_prompt_sha256"]:
                raise AssertionError(f"Negative control prompt mismatch A != C on {tid}")
            if grp_info["B"]["step1_prompt_sha256"] != grp_info["D"]["step1_prompt_sha256"]:
                raise AssertionError(f"Negative control prompt mismatch B != D on {tid}")

        heat_task_checks.append(
            {
                "task_id": tid,
                "is_negative_control": is_neg,
                "has_skill_H": has_h,
                "pos_skill_H": all_ids.index(SKILL_H_ID) if has_h else -1,
                "has_skill_R": has_r,
                "pos_skill_R": all_ids.index(SKILL_R_ID) if has_r else -1,
                "other_g2_untouched_present": [k for k in UNTOUCHED_OTHER_G2_IDS if k in all_ids],
                "orig_skills_ids": orig_sk_ids,
                "orig_mistakes_ids": orig_mk_ids,
                "groups": grp_info,
            }
        )
        p01_g2_strict = parse_heat_episode_strict(r2.get("action_events") or [], correct=bool(r2["correct"]))
        hist_heat_summary.append(
            {
                "task_id": tid,
                "is_negative_control": is_neg,
                "g0_correct": bool(ref["correct"]),
                "g0_steps": int(ref["steps"]),
                "p01_g2_correct": bool(r2["correct"]),
                "p01_g2_steps": int(r2["steps"]),
                "p01_g2_strict_heat": {k: v for k, v in p01_g2_strict.items() if k != "state_events"},
            }
        )

    post_sha = state_hash(src_dir, "tage")
    if post_sha != pre_sha:
        raise RuntimeError("Source Exp3B snapshot mutated during read-only prep!")

    original_evidence = {
        "src_exp3b_dir": str(src_dir),
        "src_p01_dir": str(p01_dir),
        "state_sha256": pre_sha,
        "split_sha256": EXPECTED_SPLIT_SHA,
        "skills": skill_evidence,
        "s6_heat_historical_verification": hist_heat_summary,
    }
    _write_json(out_dir / "original_skill_evidence.json", original_evidence)

    inv_payload = {
        "n_heat_tasks": len(heat_task_checks),
        "n_main_intervention_tasks": len(MAIN_INTERVENTION_TASK_IDS),
        "n_negative_control_tasks": 1,
        "exact_top8_matches": sum(1 for t in heat_task_checks if all(g["ids_exact_match"] for g in t["groups"].values())),
        "neg_control_prompt_A_eq_C": True,
        "neg_control_prompt_B_eq_D": True,
        "mean_memory_chars_by_group": {
            g: round(sum(t["groups"][g]["memory_chars"] for t in heat_task_checks) / len(heat_task_checks), 1)
            for g in ("A", "B", "C", "D")
        },
        "tasks": heat_task_checks,
    }
    _write_json(out_dir / "retrieval_invariance.json", inv_payload)

    manifest = {
        "design": "2x2_factorial_H_by_R",
        "skill_H": {"id": SKILL_H_ID, "name": node_map[SKILL_H_ID]["name"], "source": SKILL_H_SOURCE, "orig_chars": len(node_map[SKILL_H_ID]["content"])},
        "skill_R": {"id": SKILL_R_ID, "name": node_map[SKILL_R_ID]["name"], "source": SKILL_R_SOURCE, "orig_chars": len(node_map[SKILL_R_ID]["content"]), "g2_chars": len(frozen_g2_r)},
        "neutral_H_placeholder": {
            "name": NEUTRAL_H_NAME,
            "name_chars": len(NEUTRAL_H_NAME),
            "content": NEUTRAL_H_CONTENT,
            "content_chars": len(NEUTRAL_H_CONTENT),
            "hygiene_violations": hygiene_errs,
            "rationale": (
                "Pre-registered domain-neutral observation text matching original Skill H title (24 chars) "
                "and content (412 chars) with zero heating/holding/appliance/ignore hints."
            ),
        },
        "untouched_other_g2_skills": list(UNTOUCHED_OTHER_G2_IDS),
        "groups": {
            "A": {"H": 1, "R": 0, "meaning": "Original Mode B S6", "override_keys": [], "override_sha256": sha256_json(maps_2x2["A"])},
            "B": {"H": 1, "R": 1, "meaning": "Keep Skill H, revise ONLY Skill R (frozen P0-1 G2)", "override_keys": list(maps_2x2["B"].keys()), "override_sha256": sha256_json(maps_2x2["B"])},
            "C": {"H": 0, "R": 0, "meaning": "Neutralize Skill H (name+content), keep original Skill R", "override_keys": list(maps_2x2["C"].keys()), "override_sha256": sha256_json(maps_2x2["C"])},
            "D": {"H": 0, "R": 1, "meaning": "Neutralize Skill H (name+content), revise ONLY Skill R (frozen P0-1 G2)", "override_keys": sorted(maps_2x2["D"].keys()), "override_sha256": sha256_json(maps_2x2["D"])},
        },
        "main_intervention_task_ids": list(MAIN_INTERVENTION_TASK_IDS),
        "negative_control_task_id": NEG_CONTROL_TASK_ID,
    }
    _write_json(out_dir / "intervention_manifest.json", manifest)

    config = {
        "run_tag": args.run_tag,
        "src_exp3b_dir": str(src_dir),
        "src_p01_dir": str(p01_dir),
        "state_sha256": pre_sha,
        "split_sha256": EXPECTED_SPLIT_SHA,
        "model": args.model,
        "embed_model": args.embed_model,
        "max_steps": args.max_steps,
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "top_k": args.top_k,
        "n_tasks": len(ALL_HEAT_TASK_IDS),
        "n_repeats": args.repeats,
        "total_episodes": len(ALL_HEAT_TASK_IDS) * 4 * args.repeats,
        "concurrency": 1,
        "balanced_schedule": {str(k): list(v) for k, v in BALANCED_SCHEDULE.items()},
        "repeat_seeds": {str(k): int(v) for k, v in REPEAT_SEEDS.items()},
        "seed_supported": None,  # Populated at live eval startup
        "override_sha256": {g: sha256_json(maps_2x2[g]) for g in ("A", "B", "C", "D")},
        "script_sha256": {
            "p11_alf_core.py": _sha256_file(Path(__file__).parent / "p11_alf_core.py"),
            "build_p11_alf_interventions.py": _sha256_file(Path(__file__)),
        },
    }
    _write_json(out_dir / "config.json", config)

    print(
        f"[p11_prep] DONE -> {out_dir}\n"
        f"  neutral_H: name={len(NEUTRAL_H_NAME)}c content={len(NEUTRAL_H_CONTENT)}c hygiene_errs={len(hygiene_errs)}\n"
        f"  retrieval_invariance={inv_payload['exact_top8_matches']}/6 | neg_ctrl A==C: True, B==D: True\n"
        f"  mean_memory_chars={inv_payload['mean_memory_chars_by_group']}\n"
        f"  state_sha256 unchanged: True",
        flush=True,
    )


if __name__ == "__main__":
    main()
