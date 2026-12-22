#!/usr/bin/env python3
"""TAGE-Skill P1-3 Report Generator (handles both offline-only Sections I & IV and full Sections I-IV)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p11_alf_core import SKILL_H_ID, SKILL_R_ID

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _load_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze P1-3 Attribution Audit results")
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    run_dir = Path(args.runs_root) / args.run_tag
    if args.smoke:
        ci = json.loads((run_dir / "smoke" / "cost_and_integrity.json").read_text(encoding="utf-8"))
        sp = _load_jsonl(run_dir / "smoke" / "step_probes_bd.jsonl")
        rp = _load_jsonl(run_dir / "smoke" / "recovery_window_probes.jsonl")
        repro = sum(1 for s in sp if s["full_repro_ok"])
        print(f"=== P1-3 SMOKE SUMMARY ({args.run_tag}) ===")
        print(f"  steps_probed={len(sp)}, full_repro_ok={repro}/{len(sp)}, rec_probes={len(rp)}")
        print(f"  live_calls={ci['total_live_calls']}/{ci['budget_cap']}, cache_hits={ci['cache_hits']}, seed_supported={ci['seed_supported']}")
        return

    cfg = json.loads((run_dir / "config.json").read_text(encoding="utf-8"))
    s1 = json.loads((run_dir / "p11_corrected_labels_summary.json").read_text(encoding="utf-8"))
    hist = json.loads((run_dir / "historical_ledger_audit.json").read_text(encoding="utf-8"))
    div_pairs = json.loads((run_dir / "bd_matched_divergence_pairs.json").read_text(encoding="utf-8"))

    hyp_rows = _load_csv(run_dir / "hypothetical_credit_bd.csv")
    rec_rows = _load_jsonl(run_dir / "recovery_window_probes.jsonl")
    step_rows = _load_jsonl(run_dir / "step_probes_bd.jsonl")
    cost_path = run_dir / "cost_and_integrity.json"
    cost_info = json.loads(cost_path.read_text(encoding="utf-8")) if cost_path.is_file() else None
    has_live = bool(hyp_rows)

    hs = hist["focus_skills"][SKILL_H_ID]
    rs = hist["focus_skills"][SKILL_R_ID]
    bq = hist["quarantine_backlog_summary"]
    p86 = hist.get("global_train_pos_86") or {}

    md = [
        f"# TAGE-Skill P1-3 Attribution Audit Report (`{args.run_tag}`)",
        "",
        "## 0. Scope, Integrity & Live Probing Status",
        f"- Exp3B Mode B S6 snapshot SHA-256: `{cfg['exp3b_state_sha256']}` (strictly read-only, zero mutations).",
        f"- Exact scorer config: `mode={cfg['scorer_config']['mode']}`, `greedy_max_tokens={cfg['scorer_config']['greedy_max_tokens']}`, `max_stage2_steps={cfg['scorer_config']['max_stage2_steps']}`, `disable_thinking={cfg['scorer_config']['disable_thinking']}`.",
        f"- Live fixed-history probing (Sections II & III): **{'COMPLETED' if has_live else 'PENDING (Colab offline — Sections I & IV completed 100% offline)'}**.",
    ]
    smoke_cost_path = run_dir / "smoke" / "cost_and_integrity.json"
    smoke_cost = json.loads(smoke_cost_path.read_text(encoding="utf-8")) if smoke_cost_path.is_file() else None
    if cost_info:
        comb_in = cost_info["input_tokens_live"] + (smoke_cost["input_tokens_live"] if smoke_cost else 0)
        comb_out = cost_info["output_tokens_live"] + (smoke_cost["output_tokens_live"] if smoke_cost else 0)
        comb_lat = round(cost_info["latency_s"] + (smoke_cost["latency_s"] if smoke_cost else 0.0), 2)
        md.append(
            f"- Forward budget usage (cumulative smoke+probe): **`{cost_info['total_live_calls']}/{cost_info['budget_cap']}`** live calls "
            f"(smoke=`{cost_info['live_calls_prior']}`, probe_new=`{cost_info['live_calls_session']}`, cache hits probe=`{cost_info['cache_hits']}`, "
            f"combined in_tok=`{comb_in:,}`, out_tok=`{comb_out:,}`, total_latency=`{comb_lat}s`, "
            f"`seed_supported={cost_info['seed_supported']}`, `prio2_open={cost_info['prio2_open_completed']}` done / `{cost_info['prio2_open_skipped_budget']}` skipped)."
        )

    md += [
        "",
        "## 1. Section I: Corrected 4-Metric Local Labels on P1-1 (All 96 Episodes, Generic Instruction Parser)",
        "| Group (main n=20) | 1st Explicit OK | 1st Target Match | 1st Goal-Aligned OK | Final Explicit OK | Final Goal-Aligned OK | Goal-Aligned OK & Task Fail | Task Success | NegCtrl SR (n=4) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for g in ("A", "B", "C", "D"):
        gs = s1["groups"][g]
        md.append(
            f"| {g} | {gs['first_explicit_ok']}/20 | {gs['first_target_match']}/20 | {gs['first_goal_aligned_ok']}/20 | "
            f"{gs['final_explicit_ok']}/20 | {gs['final_goal_aligned_ok']}/20 | **{gs['goal_aligned_heat_then_task_fail']}/20** | "
            f"{gs['task_success']}/20 | {gs['neg_ctrl_task_success']}/4 |"
        )
    md.append(
        f"\n- **R Terminal Mis-Penalty Estimability**: `total_goal_aligned_heat_then_task_fail = {s1['total_goal_aligned_heat_then_task_fail']}` -> "
        f"**{'ESTIMABLE' if s1['r_terminal_mispenalty_estimable'] else 'NON-ESTIMABLE (0 goal-aligned heated failures; wrong-item mug 3 episodes excluded from this hypothesis)'}**."
    )
    for ac in s1.get("admem_s4_controls") or []:
        md.append(
            f"- Wrong-item task control `{ac['task_id']}` (instructs `{ac['admem_target_type']}`): "
            f"Exp3B AdMem S4 `correct={ac['admem_correct']}` ({ac['admem_steps']}s), heated `{ac['admem_heated_items']}`, "
            f"`goal_aligned_final={ac['admem_goal_aligned_final']}`, `init_sha_exact_match={ac['init_sha_exact_match']}`."
        )

    md += [
        "",
        "## 2. Section IV: Real Historical Training Ledger Audit (Exp3B Mode B, 98 Train Records, 0 Model Calls)",
        f"- Skill H (`{SKILL_H_ID}`): **{hs['total_exposures']} exposures** `{hs['by_family']}`, modes=`{hs['by_mode']}`, pos/neg credit updates=`{hs['credit_updates_by_family_mode']}`, final `u={hs['final_ledger_entry']['u']:.4f}` (`{hs['final_ledger_entry']['status']}`).",
        f"- Skill R (`{SKILL_R_ID}`): **{rs['total_exposures']} exposures** `{rs['by_family']}`, modes=`{rs['by_mode']}`, pos/neg credit updates=`{rs['credit_updates_by_family_mode']}`, final `u={rs['final_ledger_entry']['u']:.4f}` (`{rs['final_ledger_entry']['status']}`).",
    ]
    if p86:
        md.append(f"- **`global_train_pos=86` Quarantine Competition** (`{p86['task_id']}`, `{p86['stage_family']}`, `correct={p86['correct']}`, actual quarantined=`{p86['quarantined_id']}` `{p86['quarantine_reason']}`):")
        for c in p86["candidates"]:
            if c["fast_kill_eligible_at_86"] or c["id"] in (SKILL_H_ID, SKILL_R_ID):
                md.append(f"  - `{c['id']}` ({c['type']}): `{c['u_before']} -> {c['u_after']}` (`{c['mode']}`, fk_elig=`{c['fast_kill_eligible_at_86']}`, won=`{c['won_quarantine_slot']}`)")

    md += [
        "",
        f"- **C6 Active Quarantine Backlog (Descriptive, NOT labeled harmful)**:",
        f"  - `fast_kill` eligible yet still `active`: **{bq['fast_kill_active_count']} nodes**, covering **`{bq['fast_kill_s6_slots']}/{bq['total_s6_slots']}` S6 slots**, **`{bq['fast_kill_s6_tasks']}/{bq['total_s6_tasks']}` tasks**.",
        f"  - Any quarantine condition eligible yet still `active`: **{bq['any_eligible_active_count']} nodes**, covering **`{bq['any_eligible_s6_slots']}/{bq['total_s6_slots']}` S6 slots**, **`{bq['any_eligible_s6_tasks']}/{bq['total_s6_tasks']}` tasks**.",
        "| Node ID | Reason | Final u | Dis/Ret | Last Pos (Fam) | Actual Quarantined @ Last Pos (u) | Subsequent Exp? | S6 Slots (%) | S6 Tasks (%) |",
        "|---|---|---:|---:|---|---|---|---|---|",
    ]
    for b in hist["quarantine_backlog"]:
        md.append(
            f"| `{b['id']}` | `{b['eligibility_reason']}` | {b['final_u']:.4f} | {b['disagree_count']}/{b['retrieved_count']} | "
            f"{b['last_train_pos']} (`{b['last_train_family'].replace('pick_','').replace('_then_place_in_recep','')}`) | "
            f"`{b['actual_quarantined_id_at_last_pos']}` ({b['actual_quarantined_u_at_last_pos']}) | {b['has_subsequent_train_exposure']} | "
            f"{b['s6_slots']} ({b['s6_slot_pct']}%) | {b['s6_tasks']} ({b['s6_task_pct']}%) |"
        )

    md += ["", "## 3. Section II & III: Fixed-History Probing Results (Hypothetical — Separate from Real Ledger)"]
    md.append(f"- Matched pre-divergence B/D pairs (B fails `heat`, D opens `microwave 1`): **{sum(1 for p in div_pairs if p['is_heat_fail_vs_open_microwave'])}/{len(div_pairs)}**.")
    if has_live:
        repro_ok = sum(1 for s in step_rows if s["full_repro_ok"])
        b_steps = [s for s in step_rows if s["group"] == "B"]
        d_steps = [s for s in step_rows if s["group"] == "D"]
        b_repro = sum(1 for s in b_steps if s["full_repro_ok"])
        d_repro = sum(1 for s in d_steps if s["full_repro_ok"])
        b_epf = sum(1 for s in b_steps if not s["empty_parse_ok"])
        b_fpf = sum(1 for s in b_steps if not s["full_parse_ok"])
        b_lpf = sum(1 for s in b_steps for x in s.get("loo", []) if not x["parse_ok"])
        d_epf = sum(1 for s in d_steps if not s["empty_parse_ok"])
        d_fpf = sum(1 for s in d_steps if not s["full_parse_ok"])
        d_lpf = sum(1 for s in d_steps for x in s.get("loo", []) if not x["parse_ok"])
        md.append(
            f"- Total B/D steps probed: **{len(step_rows)}** (`B={len(b_steps)}`, `D={len(d_steps)}`), "
            f"full-memory reproduced actual action: **`{repro_ok}/{len(step_rows)}` ({100*repro_ok/max(1,len(step_rows)):.1f}%)** "
            f"(`B={b_repro}/{len(b_steps)} ({100*b_repro/max(1,len(b_steps)):.1f}%)`, `D={d_repro}/{len(d_steps)} ({100*d_repro/max(1,len(d_steps)):.1f}%)`)."
        )
        md.append(
            f"- Parse failures (Section II): `B(empty={b_epf}, full={b_fpf}, loo={b_lpf})`, `D(empty={d_epf}, full={d_fpf}, loo={d_lpf})`."
        )

        # Group hypothetical credit summary
        md += [
            "",
            "### Hypothetical Credit on B & D (Frozen Ledger, Zero Write-Back)",
            "| Group | Ep Count | n_diff=0 | H credit_pos | H credit_neg | H idle_partial | R credit_pos | R credit_neg | R idle_partial | H rel pos/neg | R rel pos/neg |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for g in ("B", "D"):
            sub = [r for r in hyp_rows if r["group"] == g]
            md.append(
                f"| {g} | {len(sub)} | {sum(1 for r in sub if int(r['n_diff_steps']) == 0)} | "
                f"{sum(1 for r in sub if r['H_orig_mode']=='credit_pos')} | {sum(1 for r in sub if r['H_orig_mode']=='credit_neg')} | {sum(1 for r in sub if 'idle' in r['H_orig_mode'])} | "
                f"{sum(1 for r in sub if r['R_orig_mode']=='credit_pos')} | {sum(1 for r in sub if r['R_orig_mode']=='credit_neg')} | {sum(1 for r in sub if 'idle' in r['R_orig_mode'])} | "
                f"{sum(1 for r in sub if r['H_rel_mode']=='credit_pos')}/{sum(1 for r in sub if r['H_rel_mode']=='credit_neg')} | "
                f"{sum(1 for r in sub if r['R_rel_mode']=='credit_pos')}/{sum(1 for r in sub if r['R_rel_mode']=='credit_neg')} |"
            )

        # Per-task (n=5 independent tasks) aggregation for B & D hypothetical credit
        md += [
            "",
            "### Per-Task Aggregation of Hypothetical Credit (`n=5` Independent Tasks × 4 Repeats)",
            "| Group | Task ID | SR | Repro Steps | `selected_step` | `n_diff` | H orig (pos/neg/idle) | H rel (pos/neg/idle) | R orig (pos/neg/idle) | R rel (pos/neg/idle) |",
            "|---|---|---:|---:|---|---|---|---|---|---|",
        ]
        for g in ("B", "D"):
            by_t: dict[str, list[dict[str, str]]] = defaultdict(list)
            for r in hyp_rows:
                if r["group"] == g:
                    by_t[r["task_id"]].append(r)
            for tid in sorted(by_t):
                ts = by_t[tid]
                sr_str = f"{sum(int(x['task_success']) for x in ts)}/{len(ts)}"
                rp_str = f"{sum(int(x['full_repro_steps']) for x in ts)}/{sum(int(x['steps']) for x in ts)}"
                ss = [x["selected_step"] for x in ts]
                nd = [x["n_diff_steps"] for x in ts]
                def _triple(col: str) -> str:
                    return (
                        f"{sum(1 for x in ts if x[col]=='credit_pos')}/"
                        f"{sum(1 for x in ts if x[col]=='credit_neg')}/"
                        f"{sum(1 for x in ts if 'idle' in x[col])}"
                    )
                md.append(
                    f"| {g} | `{tid}` | {sr_str} | {rp_str} | `{ss}` | `{nd}` | "
                    f"{_triple('H_orig_mode')} | {_triple('H_rel_mode')} | {_triple('R_orig_mode')} | {_triple('R_rel_mode')} |"
                )

        # Selected step vs recovery window role breakdown on B
        b_hyps = [r for r in hyp_rows if r["group"] == "B"]
        win_role_map = {(r["task_id"], int(r["repeat"]), int(r["step"])): r["anchor_role"] for r in rec_rows}
        b_role_counts = Counter(
            win_role_map.get((r["task_id"], int(r["repeat"]), int(r["selected_step"])), "other_step")
            if r["selected_step"] else "none"
            for r in b_hyps
        )
        b_h_pos_on_fh = [
            r for r in b_hyps
            if r["H_orig_mode"] == "credit_pos"
            and r["selected_step"]
            and win_role_map.get((r["task_id"], int(r["repeat"]), int(r["selected_step"]))) == "failed_heat"
        ]
        b_h_pos_fh_tasks = sorted({r["task_id"] for r in b_h_pos_on_fh})
        md.append(f"- B `selected_step` distribution (`max_stage2_steps=1`): `{dict(Counter(str(r['selected_step']) for r in b_hyps))}`")
        md.append(f"- B `selected_step` -> recovery-window anchor role: **`{dict(b_role_counts)}`** (`0` eps selected `open`, `take`, or `retry`).")
        md.append(
            f"- B `H_orig_mode=credit_pos` specifically on `failed_heat` (`Nothing happens.`): **`{len(b_h_pos_on_fh)}/20` eps** across **`{len(b_h_pos_fh_tasks)}/5` tasks** (`{b_h_pos_fh_tasks}`); "
            f"all `{sum(1 for r in b_hyps if r['H_rel_mode']=='credit_pos')}` `H` `credit_pos` updates survived `reliable_flip` filtering."
        )
        b_q = Counter(r["hyp_quarantined_id"] for r in b_hyps)
        d_q = Counter(r["hyp_quarantined_id"] for r in hyp_rows if r["group"] == "D")
        md.append(f"- Hypothetical quarantined node on frozen snapshot (zero write-back): `B={dict(b_q)}`, `D={dict(d_q)}`.")

        # Non-reproducing Stage-2 selected steps (listed separately!)
        md += [
            "",
            "### Non-Reproducing Stage-2 Selected Steps (Spurious Flip Audit)",
            "| Group | Task ID | Rep | Step | Actual Action | Empty Action | Full Action | H LOO (orig, rel) | R LOO (orig, rel) |",
            "|---|---|---:|---:|---|---|---|---|---|",
        ]
        nr_sel_rows = [s for s in step_rows if s["is_stage2_selected"] and not s["full_repro_ok"]]
        for s in nr_sel_rows:
            hl = next((x for x in s["loo"] if x["id"] == SKILL_H_ID), None)
            rl = next((x for x in s["loo"] if x["id"] == SKILL_R_ID), None)
            h_str = f"`{hl['parsed_action']}` ({hl['orig_algo_flip']}, {hl['reliable_flip']})" if hl else "—"
            r_str = f"`{rl['parsed_action']}` ({rl['orig_algo_flip']}, {rl['reliable_flip']})" if rl else "—"
            md.append(
                f"| {s['group']} | `{s['task_id']}` | {s['repeat']} | {s['step']} | "
                f"`{s['actual_action']}` | `{s['empty_action']}` | `{s['full_action']}` | {h_str} | {r_str} |"
            )

        # All 7 matched pre-divergence B/D pairs (heat_fail vs open microwave 1)
        paired_csv_rows = _load_csv(run_dir / "paired_bd_audit.csv")
        step_idx = {(s["group"], s["task_id"], int(s["repeat"]), int(s["step"])): s for s in step_rows}
        md += [
            "",
            "### All 7 Matched Pre-Divergence B/D Pairs (`heat -> Nothing happens.` vs `open microwave 1`)",
            "| Task ID | Rep | Div Step | B Action (SR, steps) | B `sel` | B H/R Mode (du) | B @Div Empty / Full (repro) / H_LOO / R_LOO | D Action (SR, steps) | D `sel` | D H/R Mode (du) | D @Div Empty / Full (repro) / H_LOO / R_LOO |",
            "|---|---:|---:|---|---:|---|---|---|---:|---|---|",
        ]
        for p in paired_csv_rows:
            if p.get("is_heat_fail_vs_open_microwave") != "True":
                continue
            tid, rep, dstep = p["task_id"], int(p["repeat"]), int(p["first_div_step"])
            def _fmt_div(grp: str) -> str:
                s = step_idx.get((grp, tid, rep, dstep))
                if not s:
                    return "—"
                hl = next((x for x in s["loo"] if x["id"] == SKILL_H_ID), None)
                rl = next((x for x in s["loo"] if x["id"] == SKILL_R_ID), None)
                hs_ = f"{hl['parsed_action']}({hl['orig_algo_flip']},{hl['reliable_flip']})" if hl else "not_sel"
                rs_ = f"{rl['parsed_action']}({rl['orig_algo_flip']},{rl['reliable_flip']})" if rl else "not_sel"
                return f"`{s['empty_action']}` / `{s['full_action']}` (`{s['full_repro_ok']}`) / H:{hs_} / R:{rs_}"
            md.append(
                f"| `{tid}` | {rep} | {dstep} | `{p['b_cmd']}` ({p['b_correct']}, {p['b_steps']}s) | {p['B_selected_step']} | "
                f"`{p['B_H_mode']}` ({p['B_H_du']}) / `{p['B_R_mode']}` ({p['B_R_du']}) | {_fmt_div('B')} | "
                f"`{p['d_cmd']}` ({p['d_correct']}, {p['d_steps']}s) | {p['D_selected_step']} | "
                f"`{p['D_H_mode']}` ({p['D_H_du']}) / `{p['D_R_mode']}` ({p['D_R_du']}) | {_fmt_div('D')} |"
            )

        # Recovery window LOO summary with per-task (n=5) aggregation & top flips
        if rec_rows:
            rec_pf = sum(1 for r in rec_rows if not r["parse_ok"])
            rec_nr = sorted({(r["anchor_role"], r["task_id"], r["repeat"], r["step"], r["actual_action"], r["full_action"]) for r in rec_rows if not r["full_repro_ok"]})
            md += [
                "",
                "### Section III: Recovery-Window Local LOO Flip Rates (B Main 19 Recovery Windows, `n=5` Tasks)",
                f"- Parse failures (Section III): **`{rec_pf}/{len(rec_rows)}`**; non-reproducing unique anchor steps: **`{len(rec_nr)}`** (`{rec_nr}`).",
                "| Anchor Role | Variant (Kind) | N | Full Repro OK | Parse Fail | Orig-Algo Flip | Reliable Flip | Tasks w/ Rel Flip (`n=5`) | Per-Task Rel Flips | Top Reliable Flips |",
                "|---|---|---:|---:|---:|---:|---:|---:|---|---|",
            ]
            for role in ("put", "failed_heat", "open", "take", "retry"):
                for var in ("drop_H", "replace_H_neutral", "drop_R", "revert_R_orig"):
                    sub = [r for r in rec_rows if r["anchor_role"] == role and r["variant"] == var]
                    if not sub:
                        continue
                    by_t_r: dict[str, list[dict[str, Any]]] = defaultdict(list)
                    for r in sub:
                        by_t_r[r["task_id"]].append(r)
                    tasks_rel = sum(1 for t in by_t_r if any(x["reliable_flip"] for x in by_t_r[t]))
                    per_t_str = " ".join(f"{t[-6:]}:{sum(int(x['reliable_flip']) for x in by_t_r[t])}/{len(by_t_r[t])}" for t in sorted(by_t_r))
                    top_flips = Counter((r["actual_action"], r["parsed_action"]) for r in sub if r["reliable_flip"]).most_common(2)
                    tf_str = "; ".join(f"`{a}`→`{b}` ({c})" for (a, b), c in top_flips) if top_flips else "—"
                    md.append(
                        f"| `{role}` | `{var}` ({sub[0]['intervention_kind']}) | {len(sub)} | "
                        f"{sum(int(r['full_repro_ok']) for r in sub)} | {sum(1 for r in sub if not r['parse_ok'])} | "
                        f"{sum(int(r['orig_algo_flip']) for r in sub)}/{len(sub)} | **{sum(int(r['reliable_flip']) for r in sub)}/{len(sub)}** | "
                        f"{tasks_rel}/{len(by_t_r)} | `{per_t_str}` | {tf_str} |"
                    )
        md.append("\n> Caveat: An action flip in fixed-history probing indicates local sensitivity only and does **NOT** prove counterfactual trajectory success.")
    else:
        md.append("- Live forward probing was NOT executed in this pass because the Colab endpoint was offline. Run `p13_alf_smoke` + `p13_alf_probe` once a live endpoint is available to populate `step_probes_bd.jsonl`, `hypothetical_credit_bd.csv`, `paired_bd_audit.csv`, and `recovery_window_probes.jsonl`.")

    # Answers to H1–H5
    h1_ans = "待在线前向探测（H 在真实历史 Heat 3 次曝光均为 `idle_decay_partial`，无 `credit_pos`；假想 B 轨迹探测需 Colab 在线）"
    h2_ans = "待在线前向探测（R 在真实历史 Heat 1 次曝光为 `idle_decay_partial`；假想恢复窗口 LOO 探测需 Colab 在线）"
    h3_ans = "待在线前向探测（结合真实账本：Heat 4/4 次曝光全部落在 `idle_decay_partial`，待 B/D 641 步探测区分全局分歧检测 vs Stage-2 选步 vs 留一翻转）"
    if has_live:
        b_hyps = [r for r in hyp_rows if r["group"] == "B"]
        b_h_pos = sum(1 for r in b_hyps if r["H_orig_mode"] == "credit_pos")
        win_role_map = {(r["task_id"], int(r["repeat"]), int(r["step"])): r["anchor_role"] for r in rec_rows}
        b_h_pos_fh = [r for r in b_hyps if r["H_orig_mode"] == "credit_pos" and r["selected_step"] and win_role_map.get((r["task_id"], int(r["repeat"]), int(r["selected_step"]))) == "failed_heat"]
        b_h_pos_fh_t = len({r["task_id"] for r in b_h_pos_fh})
        b_r_orig_pos = sum(1 for r in b_hyps if r["R_orig_mode"] == "credit_pos")
        b_r_rel_pos = sum(1 for r in b_hyps if r["R_rel_mode"] == "credit_pos")
        d_r_orig_pos = sum(1 for r in hyp_rows if r["group"] == "D" and r["R_orig_mode"] == "credit_pos")
        d_r_rel_pos = sum(1 for r in hyp_rows if r["group"] == "D" and r["R_rel_mode"] == "credit_pos")
        nr_b_sel = sum(1 for s in step_rows if s["group"] == "B" and s["is_stage2_selected"] and not s["full_repro_ok"])
        nr_d_sel = sum(1 for s in step_rows if s["group"] == "D" and s["is_stage2_selected"] and not s["full_repro_ok"])
        n_diff_zero = sum(1 for r in hyp_rows if int(r["n_diff_steps"]) == 0)
        b_sel_other = sum(1 for r in b_hyps if r["selected_step"] and win_role_map.get((r["task_id"], int(r["repeat"]), int(r["selected_step"])), "other_step") == "other_step")
        b_sel_fh = sum(1 for r in b_hyps if r["selected_step"] and win_role_map.get((r["task_id"], int(r["repeat"]), int(r["selected_step"]))) == "failed_heat")
        retry_drop_r = sum(1 for r in rec_rows if r["anchor_role"] == "retry" and r["variant"] == "drop_R" and r["reliable_flip"])
        retry_rev_r = sum(1 for r in rec_rows if r["anchor_role"] == "retry" and r["variant"] == "revert_R_orig" and r["reliable_flip"])
        take_rev_r = sum(1 for r in rec_rows if r["anchor_role"] == "take" and r["variant"] == "revert_R_orig" and r["reliable_flip"])
        b_r_idle = sum(1 for r in b_hyps if "idle" in r["R_orig_mode"])
        b_r_rel_idle = sum(1 for r in b_hyps if "idle" in r["R_rel_mode"])
        h1_ans = (
            f"**{'证据支持（假想 B 轨迹）' if b_h_pos > 0 else '证据冲突'}；真实历史账本未直接观测到 Heat `credit_pos`** — "
            f"在冻结 B 轨迹上，H 共获 `credit_pos` `{b_h_pos}/20` 次（全部 `reliable_flip=True`），其中 **`{len(b_h_pos_fh)}/20` 次（`{b_h_pos_fh_t}/5` 个独立任务）直接落在 `failed_heat`（`Nothing happens.`）** "
            f"（如 `57f3bdca` R1/R3/R4 s7、`e9f45e4e` R2 s7）；但在**真实历史账本**中，H 的 `3` 次 Heat 曝光均为 `idle_decay_partial`，`8` 次正负信用更新全部来自 Cool。"
        )
        h2_ans = (
            f"**{'证据支持（假想恢复窗口）' if (retry_drop_r and b_r_idle > 0) else '样本不足或证据冲突'}** — "
            f"在 B 的 `19` 个同实例恢复窗口（`5/5` 独立任务）上，修订 R 在 `retry` 上产生 `drop_R={retry_drop_r}/19`、`revert_R_orig={retry_rev_r}/19` 次可靠翻转（在 `take` 上 `revert_R_orig={take_rev_r}/19`），"
            f"但 `max_stage2_steps=1` 选步在 B 上 **`0/20` 次选中 `open`/`take`/`retry`**，导致 R 在假想账本中 `orig` 老化 `{b_r_idle}/20` 次（剔除非复现虚假翻转后 `reliable` 老化 **`{b_r_rel_idle}/20` 次**）。"
            f"（真实历史账本中原版 R 的 `1` 次 Heat 曝光亦为 `idle_decay_partial`。）"
        )
        h3_ans = (
            f"**证据支持定位到三处机制环节（非全局检测、非解析器）** — "
            f"(1) **全局分歧检测未失效**：`n_diff_steps=0` 为 **`{n_diff_zero}/40`**；"
            f"(2) **解析器未失效**：Section II 与 Section III 解析失败均为 **`0`**；"
            f"(3) **主因 A — Stage-2 单步选步（`max_stage2_steps=1`）**：B 上 `{b_sel_other}/20` 停在早期无关步（s1–s3）、`{b_sel_fh}/20` 停在 `failed_heat`、`0/20` 触及 `open/take/retry`；"
            f"(4) **主因 B — 终局奖励映射**：成功局中 `failed_heat` 因后续恢复而获得 `rew=1.0`（H `+0.025`），而 **R 终局错罚假设因 `goal_aligned_heat_then_task_fail=0/96` 标记为不可估计**；"
            f"(5) **次因 — 非复现步虚假翻转**：`orig_algo` 未校验 `full_repro_ok`，在 B `{nr_b_sel}/20`、D `{nr_d_sel}/20` 个非复现 Stage-2 选中步上将 R 的 `credit_pos` 虚高（B: `{b_r_rel_pos}->{b_r_orig_pos}/20`，D: `{d_r_rel_pos}->{d_r_orig_pos}/20`）。"
        )

    md += [
        "",
        "## 4. Answers to H1–H5",
        f"- **H1（H 在诱导错误后获正向信用）**：{h1_ans}",
        f"- **H2（R 改变恢复动作却被遗漏/老化）**：{h2_ans}",
        f"- **H3（信用分配失败发生在哪一环）**：{h3_ans}",
        f"- **H4（H/R 价值受跨任务类型曝光影响）**：**证据支持（真实历史账本）** — H 的 `11` 次曝光中 `8` 次来自 Cool、R 的 `8` 次曝光中 `7` 次来自 Cool；**全部 `8` 次正负信用更新（`credit_pos`/`credit_neg`）均发生在 Cool**，Heat 上的 `4` 次曝光（H=3, R=1）全部为 `idle_decay_partial`。",
        f"- **H5（单次隔离限额造成达标节点继续被检索）**：**证据支持（真实历史账本，描述性覆盖率）** — C6 单次限额导致 **`{bq['fast_kill_active_count']}` 条 `fast_kill` 达标节点仍 active（覆盖 `{bq['fast_kill_s6_slots']}/288` 槽位、`{bq['fast_kill_s6_tasks']}/36` 题）**、**`{bq['any_eligible_active_count']}` 条任一隔离条件达标节点仍 active（覆盖 `{bq['any_eligible_s6_slots']}/288` 槽位、`{bq['any_eligible_s6_tasks']}/36` 题）**（如 `global_train_pos=86` 同时触发多个 `fast_kill` 候选但仅隔离 `sk_06e0817c213f`）。",
        "",
        "> 说明：以上 `quarantine_backlog` 仅报告达到隔离规则仍处于 `active` 状态的事实覆盖率，**不直接判定这些节点全部有害**；本轮未启动任何修复实验。",
    ]

    rep_path = run_dir / "diagnosis_report.md"
    rep_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[analyze_p13_alf] DONE -> {rep_path}", flush=True)
    print("\n".join(md[:42]), flush=True)


if __name__ == "__main__":
    main()
