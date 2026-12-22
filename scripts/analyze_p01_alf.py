#!/usr/bin/env python3
"""P0-1 Stage 4: Comprehensive analyzer & report generator (Sections 6.1-6.4 & 7)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p01_alf_evidence_core import analyze_state_change_episode

DEFAULT_SRC_DIR = "/root/ww/hyperskill_probes/runs/colab_v6_p2_exp3b_20261221_r1/exp3b_mode_b"
RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
EXP3B_STAGES: tuple[str, ...] = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
)
SHORT_FAM = {
    "pick_and_place_simple": "pick",
    "look_at_obj_in_light": "look",
    "pick_clean_then_place_in_recep": "clean",
    "pick_heat_then_place_in_recep": "heat",
    "pick_cool_then_place_in_recep": "cool",
    "pick_two_obj_and_place": "two",
}


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _episode_counts(r: dict[str, Any]) -> dict[str, int]:
    evs = r.get("action_events") or []
    inv = sum(1 for ev in evs if ev.get("invalid"))
    nh = sum(1 for ev in evs if ev.get("nothing_happens") or ("nothing happens" in str(ev.get("observation") or "").lower()))
    rep = sum(1 for ev in evs if ev.get("repeated"))
    return {"invalid": inv, "nothing_happens": nh, "repeated": rep}


def _arm_summary(rows: list[dict[str, Any]], ov_map_ids: set[str], g0_map: dict[str, dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    ok = sum(1 for r in rows if r["correct"])
    by_fam: dict[str, dict[str, int]] = {}
    for fam in EXP3B_STAGES:
        frows = [r for r in rows if r.get("eval_family") == fam]
        by_fam[fam] = {"ok": sum(1 for r in frows if r["correct"]), "n": len(frows)}
    cnts = [_episode_counts(r) for r in rows]
    tot_calls = sum(float(r.get("actor_llm_calls") or 0) for r in rows)
    tot_tok = sum(int(r.get("actor_total_tokens") or r.get("total_tokens") or 0) for r in rows)
    mem_chars = [int(r.get("memory_chars_used") or (r.get("retrieval_debug") or {}).get("memory_chars") or 0) for r in rows]

    sc_cats: Counter[str] = Counter()
    sc_heat_cats: Counter[str] = Counter()
    sc_stats = {"attempted": 0, "valid_state": 0, "explicit_ok": 0, "first_valid_steps": [], "recovered": 0, "succ_then_fail": 0, "n": 0}
    sc_heat = {"attempted": 0, "valid_state": 0, "explicit_ok": 0, "first_valid_steps": [], "recovered": 0, "succ_then_fail": 0, "n": 0}

    for r in rows:
        tid = str(r["task_id"])
        ref_rd = (g0_map[tid].get("retrieval_debug") or {})
        all_ids = [x["id"] for x in (ref_rd.get("skills_meta") or []) + (ref_rd.get("mistakes_meta") or [])]
        cov_ids = [i for i in all_ids if i in ov_map_ids]
        sc = analyze_state_change_episode(r, cov_ids)
        if sc["is_state_change"]:
            sc_cats[sc["category"]] += 1
            sc_stats["n"] += 1
            if sc["attempted"]: sc_stats["attempted"] += 1
            if sc["executed_in_valid_state"]: sc_stats["valid_state"] += 1
            if sc["explicit_success"]: sc_stats["explicit_ok"] += 1
            if sc["first_valid_step"] is not None: sc_stats["first_valid_steps"].append(float(sc["first_valid_step"]))
            if sc["recovered_after_failure"]: sc_stats["recovered"] += 1
            if sc["succeeded_then_failed_downstream"]: sc_stats["succ_then_fail"] += 1
            if r.get("eval_family") == "pick_heat_then_place_in_recep":
                sc_heat_cats[sc["category"]] += 1
                sc_heat["n"] += 1
                if sc["attempted"]: sc_heat["attempted"] += 1
                if sc["executed_in_valid_state"]: sc_heat["valid_state"] += 1
                if sc["explicit_success"]: sc_heat["explicit_ok"] += 1
                if sc["first_valid_step"] is not None: sc_heat["first_valid_steps"].append(float(sc["first_valid_step"]))
                if sc["recovered_after_failure"]: sc_heat["recovered"] += 1
                if sc["succeeded_then_failed_downstream"]: sc_heat["succ_then_fail"] += 1

    return {
        "n": n,
        "ok": ok,
        "sr_pct": round(100.0 * ok / max(1, n), 2),
        "by_fam": by_fam,
        "mean_steps": round(_mean([float(r.get("steps") or 0) for r in rows]), 2),
        "invalid_total": sum(c["invalid"] for c in cnts),
        "nothing_happens_total": sum(c["nothing_happens"] for c in cnts),
        "repeated_total": sum(c["repeated"] for c in cnts),
        "actor_calls_total": int(tot_calls),
        "actor_calls_mean": round(tot_calls / max(1, n), 2),
        "actor_tokens_total": int(tot_tok),
        "mem_chars_mean": round(_mean([float(x) for x in mem_chars]), 1),
        "sc_categories_all": dict(sc_cats),
        "sc_categories_heat": dict(sc_heat_cats),
        "sc_all": {**{k: v for k, v in sc_stats.items() if k != "first_valid_steps"}, "first_valid_step_mean": round(_mean(sc_stats["first_valid_steps"]), 2) if sc_stats["first_valid_steps"] else None},
        "sc_heat": {**{k: v for k, v in sc_heat.items() if k != "first_valid_steps"}, "first_valid_step_mean": round(_mean(sc_heat["first_valid_steps"]), 2) if sc_heat["first_valid_steps"] else None},
    }


def _paired_block(a_map: dict[str, dict[str, Any]], b_map: dict[str, dict[str, Any]], task_ids: list[str]) -> dict[str, Any]:
    w = sum(1 for k in task_ids if a_map[k]["correct"] and not b_map[k]["correct"])
    l = sum(1 for k in task_ids if b_map[k]["correct"] and not a_map[k]["correct"])
    t = len(task_ids) - w - l
    p = exact_mcnemar_p(w, l)
    return {
        "n": len(task_ids),
        "wins": w,
        "losses": l,
        "ties": t,
        "net": w - l,
        "delta_pp": round(100.0 * (w - l) / max(1, len(task_ids)), 2),
        "p": round(p, 6),
    }


def build_report(run_tag: str, runs_root: Path, src_dir: Path, smoke: bool = False) -> tuple[dict[str, Any], str]:
    run_root = runs_root / run_tag
    audit_records = json.loads((run_root / "evidence_audit_all172.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_root / "rewrite_manifest.json").read_text(encoding="utf-8"))
    ov_g1 = json.loads((run_root / "override_map_g1.json").read_text(encoding="utf-8"))
    ov_g2 = json.loads((run_root / "override_map_g2.json").read_text(encoding="utf-8"))
    if set(ov_g1.keys()) != set(ov_g2.keys()):
        raise RuntimeError("G1 and G2 override key sets differ!")
    ov_ids = set(ov_g2.keys())

    g0_all = {str(r["task_id"]): r for r in _load_jsonl(src_dir / "eval_after_stage6__exp3b_mode_b.jsonl")}
    g1_rows = _load_jsonl(run_root / "p01_g1_placebo" / "p01_g1_placebo__r1.jsonl")
    g2_rows = _load_jsonl(run_root / "p01_g2_evidence" / "p01_g2_evidence__r1.jsonl")
    g0v_rows = _load_jsonl(run_root / "p01_g0_verify" / "p01_g0_verify__r1.jsonl")

    g1_map = {str(r["task_id"]): r for r in g1_rows}
    g2_map = {str(r["task_id"]): r for r in g2_rows}
    g0v_map = {str(r["task_id"]): r for r in g0v_rows}
    common_tids = [str(r["task_id"]) for r in g1_rows if str(r["task_id"]) in g2_map and str(r["task_id"]) in g0_all]
    if not smoke and len(common_tids) != 36:
        raise RuntimeError(f"Expected 36 paired tasks, got {len(common_tids)}")

    # Strictly verify retrieval ID & order invariance across G0, G1, G2
    for tid in common_tids:
        ref_rd = g0_all[tid]["retrieval_debug"]
        ref_sk = [x["id"] for x in ref_rd["skills_meta"]]
        ref_mk = [x["id"] for x in ref_rd["mistakes_meta"]]
        for label, mp in (("G1", g1_map), ("G2", g2_map)):
            if mp[tid]["orig_skills_ids"] != ref_sk or mp[tid]["orig_mistakes_ids"] != ref_mk:
                raise RuntimeError(f"Retrieval invariance violation in {label} on {tid}!")

    # Coverage diagnostics across all 36 G0 tasks (and common_tids)
    cov_tids = []
    uncov_tids = []
    total_slots = 0
    ov_slots = 0
    ov_hits_by_id: Counter[str] = Counter()
    for tid in common_tids:
        ref_rd = g0_all[tid]["retrieval_debug"]
        ids = [x["id"] for x in (ref_rd["skills_meta"] + ref_rd["mistakes_meta"])]
        total_slots += len(ids)
        hits = [i for i in ids if i in ov_ids]
        ov_slots += len(hits)
        for h in hits:
            ov_hits_by_id[h] += 1
        if hits:
            cov_tids.append(tid)
        else:
            uncov_tids.append(tid)

    g0_sub = [g0_all[t] for t in common_tids]
    g1_sub = [g1_map[t] for t in common_tids]
    g2_sub = [g2_map[t] for t in common_tids]

    summaries = {
        "G0_original": _arm_summary(g0_sub, ov_ids, g0_all),
        "G1_placebo": _arm_summary(g1_sub, ov_ids, g0_all),
        "G2_evidence": _arm_summary(g2_sub, ov_ids, g0_all),
    }
    if g0v_rows and all(t in g0v_map for t in common_tids):
        summaries["G0_verify"] = _arm_summary([g0v_map[t] for t in common_tids], ov_ids, g0_all)

    paired = {
        "all": {
            "G2_vs_G0": _paired_block(g2_map, g0_all, common_tids),
            "G2_vs_G1": _paired_block(g2_map, g1_map, common_tids),
            "G1_vs_G0": _paired_block(g1_map, g0_all, common_tids),
        },
        "covered": {
            "G2_vs_G0": _paired_block(g2_map, g0_all, cov_tids),
            "G2_vs_G1": _paired_block(g2_map, g1_map, cov_tids),
            "G1_vs_G0": _paired_block(g1_map, g0_all, cov_tids),
        },
        "uncovered": {
            "G2_vs_G0": _paired_block(g2_map, g0_all, uncov_tids),
            "G2_vs_G1": _paired_block(g2_map, g1_map, uncov_tids),
            "G1_vs_G0": _paired_block(g1_map, g0_all, uncov_tids),
        },
    }

    # Build Markdown report
    tag_note = " (SMOKE)" if smoke else ""
    md = [
        f"# P0-1 ALFWorld Evidence-Grounded Skill Extraction Report{tag_note} (`{run_tag}`)\n",
        f"- Source frozen snapshot: `{manifest['src_exp3b_dir']}` (`state_sha256` & `split_sha256` locked)",
        f"- Retrieval invariance check: **{len(common_tids)}/{len(common_tids)} exact Top-8 ID & order matches** across G0, G1, G2",
        f"- Override SHA-256: G1=`{manifest['override_g1_sha256'][:12]}` | G2=`{manifest['override_g2_sha256'][:12]}`\n",
        "## 6.1 Offline Skill Content Audit & Coverage Diagnostics\n",
        f"- Total nodes audited: **{manifest['n_total_audited']}** | Active: **{manifest['n_active_audited']}**",
        f"- Status (all): `{manifest['status_all']}` | Status (active): `{manifest['status_active']}`",
        f"- Actually revised (`contradicted` + valid source step IDs): **{manifest['n_revised_total']}** ({100.0*manifest['n_revised_total']/max(1,manifest['n_total_audited']):.1f}%) | Active revised: **{manifest['n_revised_active']}** ({100.0*manifest['n_revised_active']/max(1,manifest['n_active_audited']):.1f}%)",
        f"- Recovery misattributed: **{manifest['n_recovery_misattributed_total']}** total / **{manifest['n_recovery_misattributed_active']}** active",
        f"- Placebo fidelity flagged: **{manifest['n_placebo_fidelity_flagged']}**",
        f"- Eval task coverage by revised active entries: **{len(cov_tids)}/{len(common_tids)} tasks**, **{ov_slots}/{total_slots} retrieval slots**",
        f"- Length match (revised entries only): orig=`{manifest['length_summary']['total_orig_chars']}` chars (~`{manifest['length_summary']['total_orig_toks_est']}` tok) | G1=`{manifest['length_summary']['total_g1_chars']}` chars (~`{manifest['length_summary']['total_g1_toks_est']}` tok) | G2=`{manifest['length_summary']['total_g2_chars']}` chars (~`{manifest['length_summary']['total_g2_toks_est']}` tok)",
        f"- Audit+rewrite overhead: `{manifest['overhead_stats']['calls']}` LLM calls, `{manifest['overhead_stats']['input_tokens']}` in-tok, `{manifest['overhead_stats']['output_tokens']}` out-tok, parse failures=`{manifest['parse_failures']}`\n",
        "| Source Family | Total | Revised | Active | Active Revised |",
        "|---|---:|---:|---:|---:|",
    ]
    for fam, fd in manifest["by_family"].items():
        md.append(f"| `{fam}` | {fd['total']} | {fd['revised']} | {fd['active']} | {fd['active_revised']} |")

    if ov_hits_by_id:
        md.extend(["\n### Revised Active Entries Retrieved in Eval\n", "| Skill ID | Name | Source Family | Slots Retrieved | Orig -> G1 -> G2 (chars) |", "|---|---|---|---:|---|"])
        by_id_len = {x["skill_id"]: x for x in manifest["length_summary"]["per_node"]}
        by_id_rec = {x["skill_id"]: x for x in audit_records}
        for sid, cnt in ov_hits_by_id.most_common():
            rec = by_id_rec[sid]
            ln = by_id_len[sid]
            md.append(f"| `{sid}` | {rec['skill_name']} | `{rec['source_family']}` | {cnt} | {ln['orig_chars']} -> {ln['g1_chars']} -> {ln['g2_chars']} ({ln['len_diff_pct']:+.1f}%) |")

    md.extend([
        "\n## 6.2 Final Task Performance (G0 / G1 / G2)\n",
        "| Group | Overall SR | pick | look | clean | heat | cool | two | `#Steps` | Inv | NH | Rep | Calls (tot/avg) | Tokens | Mem Chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|",
    ])
    for name, st in summaries.items():
        fcells = " | ".join(f"{st['by_fam'][f]['ok']}/{st['by_fam'][f]['n']}" for f in EXP3B_STAGES)
        md.append(
            f"| `{name}` | **{st['ok']}/{st['n']} ({st['sr_pct']:.1f}%)** | {fcells} | "
            f"{st['mean_steps']:.2f} | {st['invalid_total']} | {st['nothing_happens_total']} | {st['repeated_total']} | "
            f"{st['actor_calls_total']} ({st['actor_calls_mean']:.1f}) | {st['actor_tokens_total']:,} | {st['mem_chars_mean']:.0f} |"
        )

    md.extend([
        "\n## 6.3 Local State-Change Mechanism Metrics (Heat & All State-Change Families)\n",
        "| Group | Scope | N | Attempted | Valid State | Explicit OK | 1st Valid Step | Recovered | OK->Fail Downstream | `no_comply / env_fail / ok_fail / ok_ok` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ])
    for name, st in summaries.items():
        for sc_lbl, sdict, cats in (("Heat", st["sc_heat"], st["sc_categories_heat"]), ("All-SC", st["sc_all"], st["sc_categories_all"])):
            fvs = f"{sdict['first_valid_step_mean']:.2f}" if sdict["first_valid_step_mean"] is not None else "-"
            c4 = f"{cats.get('injected_no_comply', 0)} / {cats.get('complied_env_failed', 0)} / {cats.get('local_ok_task_failed', 0)} / {cats.get('local_ok_task_ok', 0)}"
            md.append(
                f"| `{name}` | {sc_lbl} | {sdict['n']} | {sdict['attempted']} | {sdict['valid_state']} | {sdict['explicit_ok']} | "
                f"{fvs} | {sdict['recovered']} | {sdict['succ_then_fail']} | {c4} |"
            )

    md.extend(["\n## 6.4 Paired Comparisons (Exact McNemar)\n", "| Subset | Contrast | N | W/L/T | Net | Δpp | exact p |", "|---|---|---:|---|---:|---:|---:|"])
    for subset in ("all", "covered", "uncovered"):
        for cname in ("G2_vs_G0", "G2_vs_G1", "G1_vs_G0"):
            pb = paired[subset][cname]
            md.append(f"| {subset} | `{cname}` | {pb['n']} | {pb['wins']}/{pb['losses']}/{pb['ties']} | {pb['net']:+d} | {pb['delta_pp']:+.1f} | {pb['p']:.6f} |")

    # Per-task diff table (only tasks that differ across G0/G1/G2 OR all heat tasks)
    md.extend([
        "\n## Per-Task Trace Diagnostics (Heat + Any Changed Tasks)\n",
        "| Task ID | Family | Covered | G0 | G1 | G2 | G0/G1/G2 Steps | G0/G1/G2 Heat/SC Cat |",
        "|---|---|---|---|---|---|---|---|",
    ])
    task_diffs = []
    for tid in common_tids:
        fam = str(g0_all[tid]["eval_family"])
        cov = tid in cov_tids
        oks = (bool(g0_all[tid]["correct"]), bool(g1_map[tid]["correct"]), bool(g2_map[tid]["correct"]))
        if fam == "pick_heat_then_place_in_recep" or len(set(oks)) > 1:
            ref_rd = g0_all[tid]["retrieval_debug"]
            cov_ids = [x["id"] for x in (ref_rd["skills_meta"] + ref_rd["mistakes_meta"]) if x["id"] in ov_ids]
            c0 = analyze_state_change_episode(g0_all[tid], cov_ids)["category"]
            c1 = analyze_state_change_episode(g1_map[tid], cov_ids)["category"]
            c2 = analyze_state_change_episode(g2_map[tid], cov_ids)["category"]
            md.append(
                f"| `{tid}` | `{SHORT_FAM[fam]}` | {'Y' if cov else 'N'} | "
                f"{'OK' if oks[0] else 'FAIL'} | {'OK' if oks[1] else 'FAIL'} | {'OK' if oks[2] else 'FAIL'} | "
                f"{g0_all[tid]['steps']}/{g1_map[tid]['steps']}/{g2_map[tid]['steps']} | `{c0}` / `{c1}` / `{c2}` |"
            )
            task_diffs.append({"task_id": tid, "family": fam, "covered": cov, "g0": oks[0], "g1": oks[1], "g2": oks[2], "cats": [c0, c1, c2]})

    # Brief note when G0_verify exists
    if g0v_rows:
        g0_match = sum(1 for t in common_tids if t in g0v_map and bool(g0v_map[t]["correct"]) == bool(g0_all[t]["correct"]))
        md.append(f"\n> `G0_verify` vs saved `G0_original`: {g0_match}/{len([t for t in common_tids if t in g0v_map])} identical task outcomes.")

    payload = {
        "run_tag": run_tag,
        "smoke": smoke,
        "n_common": len(common_tids),
        "coverage": {"covered_tasks": len(cov_tids), "total_tasks": len(common_tids), "covered_slots": ov_slots, "total_slots": total_slots, "by_skill": dict(ov_hits_by_id)},
        "summaries": summaries,
        "paired": paired,
        "task_diffs": task_diffs,
    }
    return payload, "\n".join(md) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze P0-1 ALFWorld Evidence-Grounded Experiment")
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--src-exp3b-dir", default=DEFAULT_SRC_DIR)
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    payload, text = build_report(args.run_tag, Path(args.runs_root), Path(args.src_exp3b_dir), smoke=args.smoke)
    out_dir = Path(args.runs_root) / args.run_tag
    suffix = "_smoke" if args.smoke else ""
    (out_dir / f"p01_report{suffix}.md").write_text(text, encoding="utf-8")
    (out_dir / f"p01_report{suffix}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
