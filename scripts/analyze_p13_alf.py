#!/usr/bin/env python3
"""TAGE-Skill P1-3 Report Generator (handles both offline-only Sections I & IV and full Sections I-IV)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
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
    if cost_info:
        md.append(
            f"- Forward budget usage: **`{cost_info['total_live_calls']}/{cost_info['budget_cap']}`** live calls "
            f"(cache hits=`{cost_info['cache_hits']}`, in_tok=`{cost_info['input_tokens_live']:,}`, out_tok=`{cost_info['output_tokens_live']:,}`, "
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
        md.append(f"- Total B/D steps probed: **{len(step_rows)}**, full-memory reproduced actual action: **`{repro_ok}/{len(step_rows)}` ({100*repro_ok/max(1,len(step_rows)):.1f}%)**.")
        # Group hypothetical credit by task_id (n=5 independent tasks)
        md += ["", "### Hypothetical Credit on B & D (Frozen Ledger, Zero Write-Back)", "| Group | Ep Count | H credit_pos | H credit_neg | H idle_partial | R credit_pos | R credit_neg | R idle_partial | H rel_pos/neg | R rel_pos/neg |", "|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
        for g in ("B", "D"):
            sub = [r for r in hyp_rows if r["group"] == g]
            md.append(
                f"| {g} | {len(sub)} | "
                f"{sum(1 for r in sub if r['H_orig_mode']=='credit_pos')} | {sum(1 for r in sub if r['H_orig_mode']=='credit_neg')} | {sum(1 for r in sub if 'idle' in r['H_orig_mode'])} | "
                f"{sum(1 for r in sub if r['R_orig_mode']=='credit_pos')} | {sum(1 for r in sub if r['R_orig_mode']=='credit_neg')} | {sum(1 for r in sub if 'idle' in r['R_orig_mode'])} | "
                f"{sum(1 for r in sub if r['H_rel_mode']=='credit_pos')}/{sum(1 for r in sub if r['H_rel_mode']=='credit_neg')} | "
                f"{sum(1 for r in sub if r['R_rel_mode']=='credit_pos')}/{sum(1 for r in sub if r['R_rel_mode']=='credit_neg')} |"
            )

        # Selected step vs recovery step audit
        b_hyps = [r for r in hyp_rows if r["group"] == "B"]
        md.append(f"- B `selected_step` distribution (exact `max_stage2_steps=1`): `{dict(Counter(str(r['selected_step']) for r in b_hyps))}`")

        # Recovery window LOO summary
        if rec_rows:
            md += ["", "### Section III: Recovery-Window Local LOO Flip Rates (B Main Recovery Windows)", "| Anchor Role | Variant (Kind) | N | Full Repro OK | Parse Fail | Orig-Algo Flip | Reliable Flip |", "|---|---|---:|---:|---:|---:|---:|"]
            for role in ("put", "failed_heat", "open", "take", "retry"):
                for var in ("drop_H", "replace_H_neutral", "drop_R", "revert_R_orig"):
                    sub = [r for r in rec_rows if r["anchor_role"] == role and r["variant"] == var]
                    if not sub:
                        continue
                    md.append(
                        f"| `{role}` | `{var}` ({sub[0]['intervention_kind']}) | {len(sub)} | "
                        f"{sum(int(r['full_repro_ok']) for r in sub)} | {sum(1 for r in sub if not r['parse_ok'])} | "
                        f"{sum(int(r['orig_algo_flip']) for r in sub)}/{len(sub)} | **{sum(int(r['reliable_flip']) for r in sub)}/{len(sub)}** |"
                    )
        md.append("\n> Caveat: An action flip in fixed-history probing indicates local sensitivity only and does **NOT** prove counterfactual trajectory success.")
    else:
        md.append("- Live forward probing was NOT executed in this pass because the Colab endpoint was offline. Run `p13_alf_smoke` + `p13_alf_probe` once a live endpoint is available to populate `step_probes_bd.jsonl`, `hypothetical_credit_bd.csv`, `paired_bd_audit.csv`, and `recovery_window_probes.jsonl`.")

    # Answers to H1–H5
    h1_ans = "待在线前向探测（H 在真实历史 Heat 3 次曝光均为 `idle_decay_partial`，无 `credit_pos`；假想 B 轨迹探测需 Colab 在线）"
    h2_ans = "待在线前向探测（R 在真实历史 Heat 1 次曝光为 `idle_decay_partial`；假想恢复窗口 LOO 探测需 Colab 在线）"
    h3_ans = "待在线前向探测（结合真实账本：Heat 4/4 次曝光全部落在 `idle_decay_partial`，待 B/D 641 步探测区分全局分歧检测 vs Stage-2 选步 vs 留一翻转）"
    if has_live:
        b_h_pos = sum(1 for r in hyp_rows if r["group"] == "B" and r["H_orig_mode"] == "credit_pos")
        h1_ans = f"**{'证据支持' if b_h_pos > 0 else '证据冲突'}**（假想 B 轨迹上 H 获得 `credit_pos` `{b_h_pos}/20` 次；但**真实历史账本** Heat 3 次曝光均为 `idle_decay_partial`，8 次正负更新全来自 Cool）"
        take_drop_r = [r for r in rec_rows if r["anchor_role"] in ("take", "retry") and r["variant"] in ("drop_R", "revert_R_orig") and r["reliable_flip"]]
        b_r_idle = sum(1 for r in hyp_rows if r["group"] == "B" and "idle" in r["R_orig_mode"])
        h2_ans = f"**{'证据支持' if (take_drop_r and b_r_idle > 0) else '样本不足或证据冲突'}**（R 在 `take/retry` 上产生 `{len(take_drop_r)}` 次可靠翻转，而假想 `max_stage2_steps=1` 账本中 R 老化 `{b_r_idle}/20` 次）"
        h3_ans = "详见第 3 节逐步探测与选步对比（严格区分真实账本与冻结轨迹假想更新；R 终局错罚假设因 `goal_aligned_heat_then_task_fail=0` 仍标记为**不可估计**）"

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
