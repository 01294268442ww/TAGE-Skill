#!/usr/bin/env python3
"""Summarize P2 Experiment 3B (ALFWorld 6-Stage Sequential Forgetting & BWT)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

EXP3B_STAGES: tuple[str, ...] = (
    "pick_and_place_simple",
    "look_at_obj_in_light",
    "pick_clean_then_place_in_recep",
    "pick_heat_then_place_in_recep",
    "pick_cool_then_place_in_recep",
    "pick_two_obj_and_place",
)
SHORT_FAM: dict[str, str] = {
    "pick_and_place_simple": "pick",
    "look_at_obj_in_light": "look",
    "pick_clean_then_place_in_recep": "clean",
    "pick_heat_then_place_in_recep": "heat",
    "pick_cool_then_place_in_recep": "cool",
    "pick_two_obj_and_place": "two",
}
ARM_ORDER: tuple[str, ...] = (
    "exp3b_react",
    "exp3b_pq3",
    "exp3b_openloop",
    "exp3b_admem",
    "exp3b_tage",
    "exp3b_mode_b",
)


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


def compute_transfer_metrics(
    mat: list[list[float]],
    react_fam_sr: list[float],
) -> dict[str, float]:
    """Compute exact Forgetting, BWT, and FWT from a K x K stage-by-family matrix (values in [0, 1])."""
    k = len(mat)
    assert k == len(react_fam_sr) and all(len(row) == k for row in mat)
    final_avg = _mean(mat[k - 1])
    if k < 2:
        return {"final_avg_pct": round(100.0 * final_avg, 2), "forgetting_pp": 0.0, "bwt_pp": 0.0, "fwt_pp": 0.0}
    forgetting = _mean([max(0.0, max(mat[t][i] for t in range(i, k - 1)) - mat[k - 1][i]) for i in range(k - 1)])
    bwt = _mean([mat[k - 1][i] - mat[i][i] for i in range(k - 1)])
    fwt = _mean([mat[j - 1][j] - react_fam_sr[j] for j in range(1, k)])
    return {
        "final_avg_pct": round(100.0 * final_avg, 2),
        "forgetting_pp": round(100.0 * forgetting, 2),
        "bwt_pp": round(100.0 * bwt, 2),
        "fwt_pp": round(100.0 * fwt, 2),
    }


def summarize_dir(run_tag: str, runs_root: Path) -> tuple[dict[str, Any], str]:
    root = runs_root / run_tag
    if not root.is_dir():
        raise FileNotFoundError(f"Run directory not found: {root}")

    split_shas: dict[str, str] = {}
    react_rows: dict[str, dict[str, Any]] = {}
    react_dir = root / "exp3b_react"
    if (react_dir / "split_manifest.json").is_file():
        split_shas["exp3b_react"] = json.loads((react_dir / "split_manifest.json").read_text(encoding="utf-8"))["split_sha256"]
    for r in _load_jsonl(react_dir / "eval_react__r1.jsonl"):
        if r.get("status") == "success":
            react_rows[str(r["task_id"])] = r
    react_fam_sr = [
        _mean([1.0 if r["correct"] else 0.0 for r in react_rows.values() if r.get("eval_family") == fam])
        for fam in EXP3B_STAGES
    ]

    payload: dict[str, Any] = {"run_tag": run_tag, "stages": list(EXP3B_STAGES), "arms": {}, "matrices": {}, "contrasts": {}}
    if react_rows:
        react_vals = list(react_rows.values())
        payload["arms"]["exp3b_react"] = {
            "final_avg_pct": round(100.0 * _mean([1.0 if r["correct"] else 0.0 for r in react_vals]), 2),
            "pos_transfer_s6_pct": 0.0,
            "neg_transfer_s6_pct": 0.0,
            "pos_transfer_avg_pct": 0.0,
            "neg_transfer_avg_pct": 0.0,
            "forgetting_pp": 0.0,
            "bwt_pp": 0.0,
            "fwt_pp": 0.0,
            "train_sr_pct": None,
            "eval_steps_s6": round(_mean([float(r.get("steps") or 0.0) for r in react_vals]), 2),
            "train_calls": 0.0,
            "eval_calls_s6": round(_mean([float(r.get("actor_llm_calls") or 0.0) for r in react_vals]), 1),
            "pair_cos_s6": None,
            "active_s6": 0,
            "quar_s6": 0,
            "tot_mtok": round(sum(int(r.get("total_tokens") or 0) for r in react_vals) / 1e6, 2),
            "errs": 0,
        }

    s6_maps: dict[str, dict[str, dict[str, Any]]] = {}
    if react_rows:
        s6_maps["exp3b_react"] = react_rows

    for arm in ARM_ORDER:
        if arm == "exp3b_react":
            continue
        adir = root / arm
        if not adir.is_dir():
            continue
        mp = adir / "split_manifest.json"
        if mp.is_file():
            split_shas[arm] = json.loads(mp.read_text(encoding="utf-8"))["split_sha256"]

        train_rows: list[dict[str, Any]] = []
        stage_evals: list[dict[str, dict[str, Any]]] = []
        errs = 0
        ok_all = True
        for s in range(1, 7):
            for r in _load_jsonl(adir / f"train_stage{s}__{arm}.jsonl"):
                if r.get("status") == "success":
                    train_rows.append(r)
                else:
                    errs += 1
            ev_rows = _load_jsonl(adir / f"eval_after_stage{s}__{arm}.jsonl")
            if not ev_rows:
                ok_all = False
                break
            emap: dict[str, dict[str, Any]] = {}
            for r in ev_rows:
                if r.get("status") == "success":
                    emap[str(r["task_id"])] = r
                else:
                    errs += 1
            stage_evals.append(emap)

        if not ok_all or len(stage_evals) != 6:
            continue

        mat = [
            [
                _mean([1.0 if r["correct"] else 0.0 for r in stage_evals[s_idx].values() if r.get("eval_family") == fam])
                for fam in EXP3B_STAGES
            ]
            for s_idx in range(6)
        ]
        tm = compute_transfer_metrics(mat, react_fam_sr)

        pos_list: list[float] = []
        neg_list: list[float] = []
        for emap in stage_evals:
            ks = sorted(set(emap) & set(react_rows))
            if ks:
                pos_list.append(100.0 * sum(1 for k in ks if emap[k]["correct"] and not react_rows[k]["correct"]) / len(ks))
                neg_list.append(100.0 * sum(1 for k in ks if react_rows[k]["correct"] and not emap[k]["correct"]) / len(ks))

        s6_rows = list(stage_evals[5].values())
        s6_maps[arm] = stage_evals[5]
        pcs6 = [float(r["pair_cos_mean"]) for r in s6_rows if r.get("pair_cos_mean") is not None]
        tot_mtok = (
            sum(int(r.get("total_tokens") or 0) for r in train_rows)
            + sum(int(r.get("total_tokens") or 0) for emap in stage_evals for r in emap.values())
        ) / 1e6

        payload["matrices"][arm] = [[round(100.0 * x, 1) for x in row] for row in mat]
        payload["arms"][arm] = {
            **tm,
            "pos_transfer_s6_pct": round(pos_list[5], 2) if len(pos_list) >= 6 else None,
            "neg_transfer_s6_pct": round(neg_list[5], 2) if len(neg_list) >= 6 else None,
            "pos_transfer_avg_pct": round(_mean(pos_list), 2) if pos_list else None,
            "neg_transfer_avg_pct": round(_mean(neg_list), 2) if neg_list else None,
            "train_sr_pct": round(100.0 * _mean([1.0 if r["correct"] else 0.0 for r in train_rows]), 2) if train_rows else None,
            "eval_steps_s6": round(_mean([float(r.get("steps") or 0.0) for r in s6_rows]), 2),
            "train_calls": round(_mean([float(r.get("total_llm_calls") or 0.0) for r in train_rows]), 1) if train_rows else 0.0,
            "eval_calls_s6": round(_mean([float(r.get("actor_llm_calls") or 0.0) for r in s6_rows]), 1),
            "pair_cos_s6": round(_mean(pcs6), 3) if pcs6 else None,
            "active_s6": max((int(r.get("n_active_ledger") or 0) for r in s6_rows), default=0),
            "quar_s6": max((int(r.get("n_quarantined_ledger") or 0) for r in s6_rows), default=0),
            "tot_mtok": round(tot_mtok, 2),
            "errs": errs,
        }

    if len(set(split_shas.values())) > 1:
        raise RuntimeError(f"Split SHA mismatch across Exp 3B workers: {split_shas}")
    payload["split_sha256"] = next(iter(split_shas.values()), "")

    md = [
        f"# ALFWorld Experiment 3B Summary — 6-Stage Sequential Forgetting & BWT (`{run_tag}`)\n",
        f"- `split_sha256`: `{payload['split_sha256'][:16]}` | Eval tasks per stage: `{len(react_rows)}` (6 families balanced)\n",
        "| Method | Final Avg SR | Pos. Transfer (S6 / avg) ↑ | Neg. Transfer (S6 / avg) ↓ | Forgetting ↓ | BWT ↑ | FWT ↑ | Train SR | `#Active/#Quar` | `pair_cos (S6)` | `#Calls (tr/ev)` | `Mtok` | `errs` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    for arm in ARM_ORDER:
        st = payload["arms"].get(arm)
        if not st:
            continue
        tr_s = f"{st['train_sr_pct']:.1f}%" if st["train_sr_pct"] is not None else "-"
        pc_s = f"{st['pair_cos_s6']:.3f}" if st["pair_cos_s6"] is not None else "-"
        pt_s = f"{st['pos_transfer_s6_pct']:.1f}% / {st['pos_transfer_avg_pct']:.1f}%" if st["pos_transfer_s6_pct"] is not None else "-"
        nt_s = f"{st['neg_transfer_s6_pct']:.1f}% / {st['neg_transfer_avg_pct']:.1f}%" if st["neg_transfer_s6_pct"] is not None else "-"
        aq_s = f"{st['active_s6']}/{st['quar_s6']}" if arm != "exp3b_react" else "-"
        md.append(
            f"| `{arm}` | **{st['final_avg_pct']:.1f}%** | {pt_s} | {nt_s} | "
            f"{st['forgetting_pp']:+.2f} pp | {st['bwt_pp']:+.2f} pp | {st['fwt_pp']:+.2f} pp | "
            f"{tr_s} | {aq_s} | {pc_s} | {st['train_calls']:.1f} / {st['eval_calls_s6']:.1f} | {st['tot_mtok']:.2f} | {st['errs']} |"
        )

    contrast_rows = []
    for ref_arm in ("exp3b_tage", "exp3b_mode_b"):
        if ref_arm not in s6_maps:
            continue
        rmap = s6_maps[ref_arm]
        for oth_arm, omap in s6_maps.items():
            if oth_arm == ref_arm or (ref_arm == "exp3b_mode_b" and oth_arm == "exp3b_tage"):
                continue
            ks = sorted(set(rmap) & set(omap))
            if not ks:
                continue
            b = sum(1 for k in ks if rmap[k]["correct"] and not omap[k]["correct"])
            c = sum(1 for k in ks if omap[k]["correct"] and not rmap[k]["correct"])
            p = exact_mcnemar_p(b, c)
            dpp = 100.0 * (b - c) / len(ks)
            payload["contrasts"][f"{ref_arm}_vs_{oth_arm}"] = {"n": len(ks), "d_pp": round(dpp, 2), "wins": b, "losses": c, "p": p}
            contrast_rows.append(f"| `{ref_arm}` vs `{oth_arm}` | {len(ks)} | {dpp:+.1f} | +{b}/-{c} | {p:.4g} |")
    if contrast_rows:
        md.extend(
            [
                "\n## Stage-6 Exact McNemar Contrasts\n",
                "| Contrast | N | Δpp | +/- | exact p |",
                "|---|---:|---:|---|---:|",
                *contrast_rows,
            ]
        )

    for arm in ARM_ORDER:
        mat = payload["matrices"].get(arm)
        if not mat:
            continue
        hdr = " | ".join(SHORT_FAM[f] for f in EXP3B_STAGES)
        md.extend([f"\n### `{arm}` Transfer Matrix $R_{{s,j}}$ (%)\n", f"| After Stage | {hdr} |", "|---|" + "---:|" * 6])
        for s_idx, row in enumerate(mat, 1):
            vals = " | ".join(f"{v:.1f}%" for v in row)
            md.append(f"| S{s_idx} ({SHORT_FAM[EXP3B_STAGES[s_idx - 1]]}) | {vals} |")

    return payload, "\n".join(md) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize ALFWorld Exp 3B results")
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--runs-root", default="/root/ww/hyperskill_probes/runs")
    args = parser.parse_args()

    runs_root = Path(args.runs_root)
    payload, text = summarize_dir(args.run_tag, runs_root)
    out_dir = runs_root / args.run_tag
    (out_dir / "v6_p2_exp3b_summary.md").write_text(text, encoding="utf-8")
    (out_dir / "v6_p2_exp3b_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
