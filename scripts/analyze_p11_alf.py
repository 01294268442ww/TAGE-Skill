#!/usr/bin/env python3
"""P1-1 Stage 4: Comprehensive analyzer & report generator (Sections 10, 11, 12, 13)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p11_alf_core import (
    ALL_HEAT_TASK_IDS,
    MAIN_INTERVENTION_TASK_IDS,
    NEG_CONTROL_TASK_ID,
    compute_factorial_effects,
    parse_heat_episode_strict,
)

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
GROUPS: tuple[str, ...] = ("A", "B", "C", "D")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze P1-1 2x2 ALFWorld intervention results")
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.runs_root) / args.run_tag
    eval_dir = (run_dir / "smoke") if args.smoke else run_dir

    rows_by_g = {g: _load_jsonl(eval_dir / f"eval_{g}.jsonl") for g in GROUPS}
    if any(not rows_by_g[g] for g in GROUPS):
        raise RuntimeError(f"Missing eval JSONLs under {eval_dir}")

    inv = json.loads((run_dir / "retrieval_invariance.json").read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "intervention_manifest.json").read_text(encoding="utf-8"))
    config = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    ref_tasks = {t["task_id"]: t for t in inv["tasks"]}

    # Re-parse every episode strictly & verify retrieval + neg-control prompt invariants.
    parsed_all: list[dict[str, Any]] = []
    inv_ok = 0
    neg_prompt_checks = 0
    neg_by_rep: dict[int, dict[str, dict[str, Any]]] = {}

    for g in GROUPS:
        for r in rows_by_g[g]:
            tid = str(r["task_id"])
            ref_t = ref_tasks[tid]
            if r["orig_skills_ids"] == ref_t["orig_skills_ids"] and r["orig_mistakes_ids"] == ref_t["orig_mistakes_ids"]:
                inv_ok += 1
            else:
                raise RuntimeError(f"Retrieval invariance violation: {g} R{r['repeat']} {tid}")
            st = parse_heat_episode_strict(
                r.get("action_events") or [],
                correct=bool(r["correct"]),
                initial_observation=str(r.get("initial_observation") or ""),
            )
            rec = {
                "group": g,
                "repeat": int(r["repeat"]),
                "task_id": tid,
                "is_neg": (tid == NEG_CONTROL_TASK_ID),
                "correct": int(bool(r["correct"])),
                "steps": int(r["steps"]),
                "invalid": int(r["invalid_actions"]),
                "nothing_happens": int(r["nothing_happens"]),
                "repeated": int(r["consec_repeats"]),
                "calls": int(r["actor_llm_calls"]),
                "in_tok": int(r["actor_input_tokens"]),
                "out_tok": int(r["actor_output_tokens"]),
                "tot_tok": int(r["actor_total_tokens"]),
                "mem_chars": int(r["memory_chars_used"]),
                "prompt_sha": str(r["step1_actor_prompt_sha256"]),
                "heat_attempted": int(st["heat_attempted"]),
                "first_valid_state": int(st["first_attempt_valid_state"]),
                "placed_before_first": int(st["placed_in_appliance_before_first_heat"]),
                "first_heat_step": st["first_heat_step"],
                "first_success": int(st["first_attempt_success"]),
                "first_fail": int(st["first_attempt_failed"]),
                "same_item_recovered": int(st["same_item_recovered"]),
                "recovery_steps_delta": st["recovery_steps_delta"],
                "open_take_retry": int(st["recovery_pattern_open_take_retry"]),
                "repeat_inv_before_rec": int(st["repeat_invalid_before_recovery"]),
                "clear_unrelated": int(st["attempted_clear_unrelated_item"]),
                "explicit_heat_ok": int(st["explicit_heat_success"]),
                "downstream_fail": int(st["heat_success_downstream_fail"]),
                "heat_category": st["heat_category"],
            }
            parsed_all.append(rec)
            if rec["is_neg"]:
                neg_by_rep.setdefault(rec["repeat"], {})[g] = rec

    for rep, gmap in sorted(neg_by_rep.items()):
        if set(gmap.keys()) == set(GROUPS):
            assert gmap["A"]["prompt_sha"] == gmap["C"]["prompt_sha"], f"Neg ctrl A!=C in R{rep}"
            assert gmap["B"]["prompt_sha"] == gmap["D"]["prompt_sha"], f"Neg ctrl B!=D in R{rep}"
            neg_prompt_checks += 1

    if args.smoke:
        print(f"=== P1-1 SMOKE SUMMARY ({args.run_tag}) ===")
        print(f"  episodes={len(parsed_all)}, retrieval_inv={inv_ok}/{len(parsed_all)}, neg_prompt_checks={neg_prompt_checks}")
        for g in GROUPS:
            sub = [x for x in parsed_all if x["group"] == g]
            print(
                f"  Group {g}: ok={sum(x['correct'] for x in sub)}/{len(sub)}, "
                f"1st_ok={sum(x['first_success'] for x in sub)}/{len(sub)}, "
                f"rec={sum(x['same_item_recovered'] for x in sub)}/{len(sub)}, "
                f"h_ok={sum(x['explicit_heat_ok'] for x in sub)}/{len(sub)}, "
                f"steps={_mean([x['steps'] for x in sub]):.1f}"
            )
        return

    # Aggregate task means (5 main intervention tasks = primary causal unit; neg control separate)
    task_ids_present = sorted({x["task_id"] for x in parsed_all})
    main_tids = [t for t in MAIN_INTERVENTION_TASK_IDS if t in task_ids_present]
    repeats_present = sorted({x["repeat"] for x in parsed_all})

    def _subset_summary(sub: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(sub)
        n_att = sum(x["heat_attempted"] for x in sub)
        n_ff = sum(x["first_fail"] for x in sub)
        n_rec = sum(x["same_item_recovered"] for x in sub)
        rec_deltas = [x["recovery_steps_delta"] for x in sub if x["recovery_steps_delta"] is not None]
        fsteps = [x["first_heat_step"] for x in sub if x["first_heat_step"] is not None]
        return {
            "n": n,
            "sr": f"{sum(x['correct'] for x in sub)}/{n} ({100*_mean([x['correct'] for x in sub]):.1f}%)",
            "heat_ok": f"{sum(x['explicit_heat_ok'] for x in sub)}/{n} ({100*_mean([x['explicit_heat_ok'] for x in sub]):.1f}%)",
            "attempted": f"{n_att}/{n}",
            "first_ok": f"{sum(x['first_success'] for x in sub)}/{n} ({100*_mean([x['first_success'] for x in sub]):.1f}%)",
            "not_attempted": f"{n - n_att}/{n}",
            "placed_before_1st": f"{sum(x['placed_before_first'] for x in sub)}/{n_att}" if n_att else "0/0",
            "first_step_mean": f"{_mean(fsteps):.2f}" if fsteps else "—",
            "first_fail": f"{n_ff}/{n}",
            "rec_all": f"{n_rec}/{n} ({100*n_rec/max(1,n):.1f}%)",
            "rec_cond_desc": f"{n_rec}/{n_ff} ({100*n_rec/n_ff:.1f}%)" if n_ff else "0/0",
            "rec_steps_mean": f"{_mean(rec_deltas):.2f}" if rec_deltas else "—",
            "open_take_retry": f"{sum(x['open_take_retry'] for x in sub)}/{n}",
            "clear_unrelated": f"{sum(x['clear_unrelated'] for x in sub)}/{n}",
            "downstream_fail": f"{sum(x['downstream_fail'] for x in sub)}/{max(1, sum(x['explicit_heat_ok'] for x in sub))}",
            "steps_mean": round(_mean([x["steps"] for x in sub]), 2),
            "inv_mean": round(_mean([x["invalid"] for x in sub]), 2),
            "nh_mean": round(_mean([x["nothing_happens"] for x in sub]), 2),
            "rep_mean": round(_mean([x["repeated"] for x in sub]), 2),
            "calls_total": sum(x["calls"] for x in sub),
            "in_tok": sum(x["in_tok"] for x in sub),
            "out_tok": sum(x["out_tok"] for x in sub),
            "tot_tok": sum(x["tot_tok"] for x in sub),
            "mem_chars_mean": round(_mean([x["mem_chars"] for x in sub]), 1),
            "cats": dict(Counter(x["heat_category"] for x in sub)),
        }

    # --- paired_task_results.csv ---
    paired_csv = run_dir / "paired_task_results.csv"
    p_rows = []
    for tid in ALL_HEAT_TASK_IDS:
        row: dict[str, Any] = {"task_id": tid, "is_negative_control": int(tid == NEG_CONTROL_TASK_ID)}
        for g in GROUPS:
            sub = [x for x in parsed_all if x["task_id"] == tid and x["group"] == g]
            row[f"{g}_n"] = len(sub)
            row[f"{g}_sr"] = round(_mean([x["correct"] for x in sub]), 3)
            row[f"{g}_first_ok"] = round(_mean([x["first_success"] for x in sub]), 3)
            row[f"{g}_rec_all"] = round(_mean([x["same_item_recovered"] for x in sub]), 3)
            row[f"{g}_heat_ok"] = round(_mean([x["explicit_heat_ok"] for x in sub]), 3)
            row[f"{g}_invalid"] = round(_mean([x["invalid"] for x in sub]), 2)
            row[f"{g}_steps"] = round(_mean([x["steps"] for x in sub]), 2)
        row["d_first_ok_C_minus_A"] = round(row["C_first_ok"] - row["A_first_ok"], 3)
        row["d_first_ok_D_minus_B"] = round(row["D_first_ok"] - row["B_first_ok"], 3)
        row["d_rec_all_B_minus_A"] = round(row["B_rec_all"] - row["A_rec_all"], 3)
        row["d_rec_all_D_minus_C"] = round(row["D_rec_all"] - row["C_rec_all"], 3)
        row["d_sr_D_minus_A"] = round(row["D_sr"] - row["A_sr"], 3)
        p_rows.append(row)
    with paired_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(p_rows[0].keys()))
        w.writeheader()
        w.writerows(p_rows)

    # --- factorial_effects.csv (STRICTLY task-level n=5 main tasks, NOT 96 i.i.d.) ---
    metrics_spec = (
        ("first_attempt_success", "first_success"),
        ("recovery_all_tasks", "same_item_recovered"),
        ("explicit_heat_success", "explicit_heat_ok"),
        ("task_success_sr", "correct"),
        ("invalid_actions", "invalid"),
        ("total_steps", "steps"),
    )
    fac_results: dict[str, dict[str, Any]] = {}
    fac_rows = []
    for m_label, m_key in metrics_spec:
        tmeans = {
            tid: {g: _mean([x[m_key] for x in parsed_all if x["task_id"] == tid and x["group"] == g]) for g in GROUPS}
            for tid in main_tids
        }
        fe = compute_factorial_effects(tmeans)
        fac_results[m_label] = fe
        for eff_name in ("C_minus_A", "D_minus_B", "B_minus_A", "D_minus_C", "Effect_remove_H", "Effect_revise_R", "Interaction"):
            ed = fe[eff_name]
            fac_rows.append(
                {
                    "metric": m_label,
                    "scope": f"main_n{len(main_tids)}_tasks",
                    "n_tasks": fe["n_tasks"],
                    "mean_A": fe["mean_A"],
                    "mean_B": fe["mean_B"],
                    "mean_C": fe["mean_C"],
                    "mean_D": fe["mean_D"],
                    "effect_name": eff_name,
                    "effect_mean": ed["mean"],
                    "effect_min": ed["min"],
                    "effect_max": ed["max"],
                    "pos_tie_neg": ed["pos_tie_neg"],
                    "exact_sign_p": ed["exact_sign_p"],
                }
            )
    fac_csv = run_dir / "factorial_effects.csv"
    with fac_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fac_rows[0].keys()))
        w.writeheader()
        w.writerows(fac_rows)

    # --- repeat_variability.csv ---
    rep_csv = run_dir / "repeat_variability.csv"
    rep_rows = []
    for rep in repeats_present:
        for scope, pred in (("main_5", lambda x: not x["is_neg"]), ("neg_ctrl_1", lambda x: x["is_neg"])):
            for g in GROUPS:
                sub = [x for x in parsed_all if x["repeat"] == rep and x["group"] == g and pred(x)]
                if not sub:
                    continue
                rep_rows.append(
                    {
                        "repeat": rep,
                        "scope": scope,
                        "group": g,
                        "n": len(sub),
                        "sr": round(_mean([x["correct"] for x in sub]), 3),
                        "first_ok": round(_mean([x["first_success"] for x in sub]), 3),
                        "rec_all": round(_mean([x["same_item_recovered"] for x in sub]), 3),
                        "heat_ok": round(_mean([x["explicit_heat_ok"] for x in sub]), 3),
                        "steps_mean": round(_mean([x["steps"] for x in sub]), 2),
                        "invalid_mean": round(_mean([x["invalid"] for x in sub]), 2),
                    }
                )
    with rep_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rep_rows[0].keys()))
        w.writeheader()
        w.writerows(rep_rows)

    # --- cost_breakdown.csv ---
    cost_csv = run_dir / "cost_breakdown.csv"
    cost_rows = []
    sum_all = {g: _subset_summary([x for x in parsed_all if x["group"] == g]) for g in GROUPS}
    sum_main = {g: _subset_summary([x for x in parsed_all if x["group"] == g and not x["is_neg"]]) for g in GROUPS}
    sum_neg = {g: _subset_summary([x for x in parsed_all if x["group"] == g and x["is_neg"]]) for g in GROUPS}
    for g in GROUPS:
        s = sum_all[g]
        cost_rows.append(
            {
                "group": g,
                "episodes": s["n"],
                "calls_total": s["calls_total"],
                "in_tok": s["in_tok"],
                "out_tok": s["out_tok"],
                "tot_tok": s["tot_tok"],
                "steps_mean": s["steps_mean"],
                "inv_mean": s["inv_mean"],
                "nh_mean": s["nh_mean"],
                "rep_mean": s["rep_mean"],
                "mem_chars_mean": s["mem_chars_mean"],
            }
        )
    with cost_csv.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(cost_rows[0].keys()))
        w.writeheader()
        w.writerows(cost_rows)

    # --- Objective Section 12 summary ---
    ef_first_h = fac_results["first_attempt_success"]["Effect_remove_H"]["mean"]
    ef_first_r = fac_results["first_attempt_success"]["Effect_revise_R"]["mean"]
    ef_rec_r = fac_results["recovery_all_tasks"]["Effect_revise_R"]["mean"]
    ef_sr_r = fac_results["task_success_sr"]["Effect_revise_R"]["mean"]
    neg_sr_spread = max(_mean([x["correct"] for x in parsed_all if x["is_neg"] and x["group"] == g]) for g in GROUPS) - min(_mean([x["correct"] for x in parsed_all if x["is_neg"] and x["group"] == g]) for g in GROUPS)

    verdict_bits = []
    if ef_first_h >= 0.20:
        verdict_bits.append(f"Removing H raises first-attempt success (Effect_remove_H={ef_first_h:+.3f}), consistent with H inducing first-attempt errors (H1).")
    else:
        verdict_bits.append(f"Removing H shows small/null effect on first-attempt success (Effect_remove_H={ef_first_h:+.3f}); do not overclaim H alone causes first errors.")
    if ef_rec_r >= 0.20 and ef_first_r < 0.20:
        verdict_bits.append(f"Revising R raises recovery after failure (Effect_revise_R={ef_rec_r:+.3f}) without strongly changing first-attempt accuracy ({ef_first_r:+.3f}), supporting pure recovery role (H2).")
    elif ef_first_r >= 0.20:
        verdict_bits.append(f"Revising R also lifts first-attempt success (Effect_revise_R={ef_first_r:+.3f}; recovery={ef_rec_r:+.3f}), indicating both preventive and recovery effects.")
    else:
        verdict_bits.append(f"Revising R alone shows modest recovery shift (Effect_revise_R={ef_rec_r:+.3f}, SR={ef_sr_r:+.3f}); check multi-skill synergy with other P0-1 revised skills.")
    if neg_sr_spread > 0.25:
        verdict_bits.append(f"WARNING: Negative-control spread across identical prompts reached {neg_sr_spread:.2f}; compare intervention effects carefully against FP8/batching noise.")

    md = [
        f"# P1-1 ALFWorld Error-Inducing vs Recovery Skill Intervention (`{args.run_tag}`)",
        "",
        "## 0. Protocol, Retrieval Invariance & Seed Audit",
        f"- Model: `{config.get('model_resolved') or config.get('model')}`, `max_steps={config['max_steps']}`, `max_tokens={config['max_tokens']}`, `temperature={config['temperature']}`, `disable_thinking={config['disable_thinking']}`, `concurrency=1`",
        f"- Explicit backend `seed` supported: **`{config.get('seed_supported')}`** (if `False`, repeats measure FP8/batching variability, NOT independent model seeds).",
        f"- Episodes verified: **{len(parsed_all)}** (`6` tasks × `4` groups × `{len(repeats_present)}` repeats), retrieval ID/order invariance: **`{inv_ok}/{len(parsed_all)}`**",
        f"- Negative control (`{NEG_CONTROL_TASK_ID}`) exact Step-1 prompt SHA-256 checks (`A==C` & `B==D`): **`{neg_prompt_checks}/{len(repeats_present)}`**",
        f"- Untouched other P0-1 G2 skills in Group B/D: `{manifest['untouched_other_g2_skills']}`",
        f"- Neutral H=0 placeholder (`{manifest['neutral_H_placeholder']['name']}`): `{manifest['neutral_H_placeholder']['content_chars']}` chars (orig `{manifest['skill_H']['orig_chars']}`), hygiene violations=`{len(manifest['neutral_H_placeholder']['hygiene_violations'])}`",
        "",
        "## 1. Main Intervention Subset (`n=5` tasks with H & R, `20` eps/group)",
        "| Group (H,R) | SR | Heat OK | First-Try OK | Not Attempted | Placed Before 1st | 1st Fail | Rec (All Tasks) | Rec (Cond. Desc.) | Rec ΔSteps | Open→Take→Retry | Clear Unrelated | Steps | Inv | NH | Rep | Mem Chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    labels = {"A": "A (1,0)", "B": "B (1,1)", "C": "C (0,0)", "D": "D (0,1)"}
    for g in GROUPS:
        s = sum_main[g]
        md.append(
            f"| {labels[g]} | {s['sr']} | {s['heat_ok']} | {s['first_ok']} | {s['not_attempted']} | {s['placed_before_1st']} | "
            f"{s['first_fail']} | {s['rec_all']} | {s['rec_cond_desc']} | {s['rec_steps_mean']} | {s['open_take_retry']} | "
            f"{s['clear_unrelated']} | {s['steps_mean']} | {s['inv_mean']} | {s['nh_mean']} | {s['rep_mean']} | {s['mem_chars_mean']} |"
        )

    md += [
        "",
        "## 2. Negative Control Subset (`n=1` task without H, `4` eps/group; `A==C`, `B==D`)",
        "| Group (H,R) | SR | Heat OK | First-Try OK | Rec (All Tasks) | Steps | Inv | NH | Mem Chars |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in GROUPS:
        s = sum_neg[g]
        md.append(
            f"| {labels[g]} | {s['sr']} | {s['heat_ok']} | {s['first_ok']} | {s['rec_all']} | {s['steps_mean']} | {s['inv_mean']} | {s['nh_mean']} | {s['mem_chars_mean']} |"
        )

    md += [
        "",
        f"## 3. Task-Level 2×2 Factorial Effects (`n={len(main_tids)}` Independent Main Tasks — NOT {len(parsed_all)} i.i.d.)",
        "| Metric | Mean A/B/C/D | C−A | D−B | Effect_remove_H [min, max] (pos/tie/neg, p) | B−A | D−C | Effect_revise_R [min, max] (pos/tie/neg, p) | Interaction |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for m_label, _ in metrics_spec:
        fe = fac_results[m_label]
        eh = fe["Effect_remove_H"]
        er = fe["Effect_revise_R"]
        ei = fe["Interaction"]
        md.append(
            f"| `{m_label}` | {fe['mean_A']:.2f}/{fe['mean_B']:.2f}/{fe['mean_C']:.2f}/{fe['mean_D']:.2f} | "
            f"{fe['C_minus_A']['mean']:+.2f} | {fe['D_minus_B']['mean']:+.2f} | "
            f"**{eh['mean']:+.2f}** [{eh['min']:+.2f}, {eh['max']:+.2f}] ({eh['pos_tie_neg']}, p={eh['exact_sign_p']:.4f}) | "
            f"{fe['B_minus_A']['mean']:+.2f} | {fe['D_minus_C']['mean']:+.2f} | "
            f"**{er['mean']:+.2f}** [{er['min']:+.2f}, {er['max']:+.2f}] ({er['pos_tie_neg']}, p={er['exact_sign_p']:.4f}) | "
            f"{ei['mean']:+.2f} ({ei['pos_tie_neg']}) |"
        )

    md += [
        "",
        "## 4. Per-Task Summary (Aggregated Across Repeats)",
        "| Task ID | NegCtrl | A/B/C/D SR | A/B/C/D 1st-OK | A/B/C/D Rec-All | A/B/C/D Heat-OK | A/B/C/D Steps |",
        "|---|---:|---|---|---|---|---|",
    ]
    for r in p_rows:
        md.append(
            f"| `{r['task_id']}` | {'Y' if r['is_negative_control'] else 'N'} | "
            f"{r['A_sr']:.2f}/{r['B_sr']:.2f}/{r['C_sr']:.2f}/{r['D_sr']:.2f} | "
            f"{r['A_first_ok']:.2f}/{r['B_first_ok']:.2f}/{r['C_first_ok']:.2f}/{r['D_first_ok']:.2f} | "
            f"{r['A_rec_all']:.2f}/{r['B_rec_all']:.2f}/{r['C_rec_all']:.2f}/{r['D_rec_all']:.2f} | "
            f"{r['A_heat_ok']:.2f}/{r['B_heat_ok']:.2f}/{r['C_heat_ok']:.2f}/{r['D_heat_ok']:.2f} | "
            f"{r['A_steps']:.1f}/{r['B_steps']:.1f}/{r['C_steps']:.1f}/{r['D_steps']:.1f} |"
        )

    md += [
        "",
        "## 5. Objective Interpretation & Limitations (Section 12)",
        *[f"- {b}" for b in verdict_bits],
        "- **Neutral Placeholder Limitation**: Replacing Skill H with a 412-char neutral observation entry removes H's erroneous sequence without reordering Top-8, but a neutral slot itself may mildly alter attention compared to an informative skill.",
        "- **Attribution Scope (H4)**: P1-1 tests behavioral local causation (H1–H3) only; do NOT claim credit-assignment failure without pairing with P1-3's attribution audit.",
        "- **Conditional Recovery Note**: `Rec (Cond. Desc.)` conditions on the post-intervention subset that failed first and is strictly descriptive.",
        f"- **Statistical Power**: Only `n={len(main_tids)}` independent main tasks receive H+R; exact sign-test p-values are directional only.",
    ]

    rep_md = run_dir / "diagnosis_report.md"
    rep_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[analyze_p11_alf] DONE -> {rep_md}", flush=True)
    print("\n".join(md[:38]), flush=True)


if __name__ == "__main__":
    main()
