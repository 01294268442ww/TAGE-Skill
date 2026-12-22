#!/usr/bin/env python3
"""Summary & 2x2 interaction analyzer for Route B Minimal 2x2 on ALFWorld Exp3B."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rb2x2_alf_core import compute_2x2_interaction, exact_mcnemar_p

RUNS_ROOT = Path("/root/ww/hyperskill_probes/runs")
ARMS: tuple[tuple[str, str], ...] = (
    ("G0", "rb2x2_g0_orig"),
    ("G1", "rb2x2_g1_write"),
    ("G2", "rb2x2_g2_gov"),
    ("G3", "rb2x2_g3_full"),
)
FAMILIES = (
    ("pick", "pick_and_place_simple"),
    ("look", "look_at_obj_in_light"),
    ("clean", "pick_clean_then_place_in_recep"),
    ("heat", "pick_heat_then_place_in_recep"),
    ("cool", "pick_cool_then_place_in_recep"),
    ("two", "pick_two_obj_and_place"),
)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze Route B Minimal 2x2 on Exp3B")
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--runs-root", default=str(RUNS_ROOT))
    args = parser.parse_args()

    run_dir = Path(args.runs_root) / args.run_tag
    arm_data: dict[str, dict[str, Any]] = {}
    eval_stages: list[int] = []
    protocol_scope = "dev_exp3b_s456_exploratory"

    for label, arm in ARMS:
        adir = run_dir / arm
        if not adir.is_dir():
            continue
        trs: list[dict[str, Any]] = []
        for st in range(1, 7):
            trs.extend(_load_jsonl(adir / f"train_stage{st}__{arm}.jsonl"))
        if trs:
            protocol_scope = str(trs[0].get("protocol_scope") or protocol_scope)
        ev_by_st: dict[int, list[dict[str, Any]]] = {}
        for st in range(1, 7):
            ep = adir / f"eval_after_stage{st}__{arm}.jsonl"
            if ep.is_file():
                ev_by_st[st] = _load_jsonl(ep)
        if not eval_stages and ev_by_st:
            eval_stages = sorted(ev_by_st.keys())

        lg_path = adir / "tage_ledger.json"
        lg = json.loads(lg_path.read_text(encoding="utf-8")) if lg_path.is_file() else {}
        entries = lg.get("entries") or {}
        n_act = sum(1 for e in entries.values() if e.get("status") == "active")
        n_quar = sum(1 for e in entries.values() if e.get("status") != "active")

        n_tr = max(1, len(trs))
        n_095 = sum(1 for r in trs if r.get("tage_r_ref") is not None and abs(float(r["tage_r_ref"]) - 0.95) < 1e-6)
        tot_nonrepro = sum(int(r["tage_nonrepro_diff_steps"]) for r in trs if str(r.get("tage_nonrepro_diff_steps", "")) != "")
        tot_veto = sum(int(r.get("tage_vetoed_fail_flips") or 0) for r in trs)
        tot_rec_pair = sum(1 for r in trs if r.get("tage_recovery_pair_selected"))
        tot_demoted = sum(int(r.get("evidence_demoted_skills") or 0) for r in trs)
        tot_tok = sum(int(r.get("total_tokens") or 0) for r in trs) + sum(
            int(r.get("total_tokens") or 0) for rows in ev_by_st.values() for r in rows
        )
        avg_tr_calls = sum(int(r.get("total_llm_calls") or 0) for r in trs) / float(n_tr)

        st_sr: dict[int, float] = {}
        st_heat: dict[int, tuple[int, int]] = {}
        st_fam_s6: dict[str, str] = {}
        for st, erows in ev_by_st.items():
            st_sr[st] = sum(1 for r in erows if r.get("correct")) / float(max(1, len(erows)))
            hr = [r for r in erows if r.get("eval_family") == "pick_heat_then_place_in_recep"]
            st_heat[st] = (sum(1 for r in hr if r.get("correct")), len(hr))
        s6 = ev_by_st.get(6) or []
        avg_ev_steps = sum(int(r.get("steps") or 0) for r in s6) / float(max(1, len(s6)))
        avg_mem_chars = sum(int(r.get("memory_chars") or 0) for r in s6) / float(max(1, len(s6)))
        for short, full in FAMILIES:
            fr = [r for r in s6 if r.get("eval_family") == full]
            st_fam_s6[short] = f"{sum(1 for r in fr if r.get('correct'))}/{len(fr)}"

        arm_data[label] = {
            "arm": arm,
            "n_train": len(trs),
            "train_sr_pct": round(100.0 * sum(1 for r in trs if r.get("correct")) / float(n_tr), 1),
            "avg_train_calls": round(avg_tr_calls, 1),
            "s6_sr": st_sr.get(6, 0.0),
            "s6_correct": sum(1 for r in s6 if r.get("correct")),
            "s6_n": len(s6),
            "stage_sr": {str(st): round(100.0 * v, 1) for st, v in st_sr.items()},
            "stage_heat": {str(st): f"{h}/{t}" for st, (h, t) in st_heat.items()},
            "s6_heat_rate": (st_heat[6][0] / float(max(1, st_heat[6][1]))) if 6 in st_heat else 0.0,
            "heat_forget_s4_s6_pp": (
                round(100.0 * (st_heat[4][0] / max(1, st_heat[4][1]) - st_heat[6][0] / max(1, st_heat[6][1])), 1)
                if (4 in st_heat and 6 in st_heat) else None
            ),
            "s6_by_family": st_fam_s6,
            "s6_avg_steps": round(avg_ev_steps, 2),
            "s6_avg_mem_chars": round(avg_mem_chars, 1),
            "active_quar": f"{n_act}/{n_quar}",
            "r_ref_095_cnt": n_095,
            "nonrepro_filtered": tot_nonrepro,
            "vetoed_fail_flips": tot_veto,
            "recovery_pairs_probed": tot_rec_pair,
            "evidence_demoted_skills": tot_demoted,
            "total_mtok": round(tot_tok / 1e6, 2),
            "s6_by_tid": {str(r["task_id"]): bool(r.get("correct")) for r in s6},
        }

    # 2x2 interactions (S6 Overall & S6 Heat)
    has_all4 = all(lbl in arm_data for lbl, _ in ARMS)
    inter_s6 = compute_2x2_interaction(
        arm_data["G0"]["s6_sr"], arm_data["G1"]["s6_sr"], arm_data["G2"]["s6_sr"], arm_data["G3"]["s6_sr"]
    ) if has_all4 else None
    inter_heat = compute_2x2_interaction(
        arm_data["G0"]["s6_heat_rate"], arm_data["G1"]["s6_heat_rate"], arm_data["G2"]["s6_heat_rate"], arm_data["G3"]["s6_heat_rate"]
    ) if has_all4 else None

    # Paired exact McNemar contrasts on S6
    contrasts = [("G3", "G0"), ("G3", "G1"), ("G3", "G2"), ("G1", "G0"), ("G2", "G0"), ("G2", "G1")]
    paired_rows: list[dict[str, Any]] = []
    for a, b in contrasts:
        if a not in arm_data or b not in arm_data:
            continue
        ma, mb = arm_data[a]["s6_by_tid"], arm_data[b]["s6_by_tid"]
        tids = sorted(set(ma) & set(mb))
        wins = sum(1 for t in tids if ma[t] and not mb[t])
        losses = sum(1 for t in tids if not ma[t] and mb[t])
        ties = len(tids) - wins - losses
        paired_rows.append({
            "contrast": f"{a}_vs_{b}",
            "n_tasks": len(tids),
            "a_sr_pct": round(100.0 * sum(ma[t] for t in tids) / max(1, len(tids)), 2),
            "b_sr_pct": round(100.0 * sum(mb[t] for t in tids) / max(1, len(tids)), 2),
            "delta_pp": round(100.0 * (wins - losses) / max(1, len(tids)), 2),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "exact_mcnemar_p": round(exact_mcnemar_p(wins, losses), 6),
        })
    _write_csv(run_dir / "rb2x2_paired_results.csv", paired_rows)

    summary_obj = {
        "run_tag": args.run_tag,
        "protocol_scope": protocol_scope,
        "eval_stages": eval_stages,
        "arms": arm_data,
        "interaction_s6_overall": inter_s6,
        "interaction_s6_heat": inter_heat,
        "paired_contrasts_s6": paired_rows,
    }
    (run_dir / "rb2x2_summary.json").write_text(
        json.dumps(summary_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    md = [
        f"# Route B Minimal 2×2 — ALFWorld Exp3B (`{args.run_tag}`)",
        "",
        f"- **Protocol scope**: `{protocol_scope}` (eval stages: `{eval_stages}`; **exploratory dev benchmark** — do NOT mix with original 6-stage `S1..S6` tables without annotation).",
        "- **Aligned config**: Black-box Mode B, `actor_max_tokens = scorer_max_tokens = 128`, `top_k=8`, `split_seed=2026`, `u_init=0.5`, `eta_pos=0.5`, `eta_neg=1.0`, `delta_idle=0.10`, `fast_kill_u=-0.5`, C6 single-demote cap.",
        "",
        "## 1. Stage-4/5/6 SR & Heat Forgetting",
        "| Group | Arm | S4 SR | S5 SR | S6 SR | Heat S4→S5→S6 | Heat Forget (S4→S6) | Train SR | `#Act/#Quar` | `r_ref=0.95` | NonRepro Filt | Vetoed Flips | Rec Pairs | Demoted Sk | `#Calls(tr)` | `Mtok` | `MemCh(S6)` |",
        "|---|---|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, _ in ARMS:
        if label not in arm_data:
            continue
        d = arm_data[label]
        sh = "→".join(d["stage_heat"].get(str(s), "—") for s in (4, 5, 6))
        md.append(
            f"| **{label}** | `{d['arm']}` | {d['stage_sr'].get('4', '—')}% | {d['stage_sr'].get('5', '—')}% | "
            f"**{d['s6_correct']}/{d['s6_n']} ({round(100*d['s6_sr'],1)}%)** | `{sh}` | {d['heat_forget_s4_s6_pp']} pp | "
            f"{d['train_sr_pct']}% | `{d['active_quar']}` | {d['r_ref_095_cnt']}/{d['n_train']} | "
            f"{d['nonrepro_filtered']} | {d['vetoed_fail_flips']} | {d['recovery_pairs_probed']} | {d['evidence_demoted_skills']} | "
            f"{d['avg_train_calls']} | {d['total_mtok']} | {d['s6_avg_mem_chars']} |"
        )

    if inter_s6 and inter_heat:
        md += [
            "",
            "## 2. 2×2 Factorial Effects & Interaction (`G3 - G2 - G1 + G0`)",
            f"- **S6 Overall SR**: G0={inter_s6['G0']}, G1={inter_s6['G1']}, G2={inter_s6['G2']}, G3={inter_s6['G3']} | `Effect_Write={inter_s6['effect_write']:+.4f}`, `Effect_Gov={inter_s6['effect_gov']:+.4f}`, **`Interaction={inter_s6['interaction']:+.4f}`** → **`{inter_s6['case']}`**",
            f"- **S6 Heat SR**: G0={inter_heat['G0']}, G1={inter_heat['G1']}, G2={inter_heat['G2']}, G3={inter_heat['G3']} | `Effect_Write={inter_heat['effect_write']:+.4f}`, `Effect_Gov={inter_heat['effect_gov']:+.4f}`, **`Interaction={inter_heat['interaction']:+.4f}`** → **`{inter_heat['case']}`**",
        ]

    md += [
        "",
        "## 3. S6 Per-Family Breakdown",
        "| Group | pick | look | clean | heat | cool | two | Avg Steps |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for label, _ in ARMS:
        if label not in arm_data:
            continue
        d = arm_data[label]
        bf = d["s6_by_family"]
        md.append(f"| **{label}** | {bf['pick']} | {bf['look']} | {bf['clean']} | **{bf['heat']}** | {bf['cool']} | {bf['two']} | {d['s6_avg_steps']} |")

    md += [
        "",
        "## 4. Exact McNemar Paired Contrasts (S6, `n=36` Exploratory)",
        "| Contrast | N | A SR% | B SR% | Δpp | W/L/T | Exact p |",
        "|---|---:|---:|---:|---:|---|---:|",
    ]
    for p in paired_rows:
        md.append(
            f"| `{p['contrast']}` | {p['n_tasks']} | {p['a_sr_pct']}% | {p['b_sr_pct']}% | {p['delta_pp']:+.2f} | "
            f"{p['wins']}/{p['losses']}/{p['ties']} | {p['exact_mcnemar_p']} |"
        )
    md.append("\n> Caveat: `n=36` held-out tasks in Exp3B provide exploratory directional evidence only; confirm winning configurations on independent seeds and external benchmarks.")

    out_md = run_dir / "rb2x2_summary.md"
    out_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[analyze_rb2x2] DONE -> {out_md}", flush=True)
    print("\n".join(md[:22]), flush=True)


if __name__ == "__main__":
    main()
