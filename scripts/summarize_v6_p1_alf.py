#!/usr/bin/env python3
"""Summarize P1 ALFWorld-134 results: Seed-1 ablations, external baselines & 3-seed mean/std."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _std(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    m = _mean(vals)
    return math.sqrt(sum((x - m) ** 2 for x in vals) / (len(vals) - 1))


def _load_arm(dir_path: Path, arm: str) -> tuple[dict[str, dict[str, Any]], int]:
    jpath = dir_path / f"{arm}__r1.jsonl"
    rows: dict[str, dict[str, Any]] = {}
    errs = 0
    if jpath.is_file():
        for line in jpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            if obj.get("status") == "success":
                rows[str(obj["task_id"])] = obj
            else:
                errs += 1
    return rows, errs


def _arm_stats(rmap: dict[str, dict[str, Any]], errs: int) -> dict[str, Any] | None:
    if not rmap:
        return None
    rows = list(rmap.values())
    sr = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in rows])
    steps = _mean([float(r.get("steps") or 0) for r in rows])
    act_c = _mean([float(r.get("actor_llm_calls") or 0) for r in rows])
    ovh_c = _mean([float(r.get("overhead_llm_calls") or 0) for r in rows])
    tot_c = _mean([float(r.get("total_llm_calls") or (float(r.get("actor_llm_calls") or 0) + float(r.get("overhead_llm_calls") or 0))) for r in rows])
    mtok = sum(int(r.get("total_tokens") or 0) for r in rows) / 1e6
    pcs = [float(r["pair_cos_mean"]) for r in rows if r.get("pair_cos_mean") is not None]
    last = sorted(rows, key=lambda r: str(r.get("task_id")))[-1]
    return {
        "n": len(rows), "sr": round(sr, 2), "steps": round(steps, 2),
        "act_calls": round(act_c, 1), "ovh_calls": round(ovh_c, 1), "tot_calls": round(tot_c, 1),
        "tot_mtok": round(mtok, 2), "pair_cos": round(_mean(pcs), 3) if pcs else None,
        "quar": max((int(r.get("n_quarantined_ledger") or 0) for r in rows), default=0),
        "errs": errs, "order_seed": last.get("order_seed", 0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize P1 ALFWorld-134 suites")
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args()

    runs_root = Path("/root/ww/hyperskill_probes/runs")
    cur_dir = runs_root / args.run_tag
    v6_dir = runs_root / "colab_v6_main_pro6000"
    v6_ab_dir = runs_root / "colab_v6_ablation_pro6000"
    v5_dir = runs_root / "colab_v5_dual_pro6000"

    # Reference Seed-1 runs (when present)
    ref_tage, _ = _load_arm(v6_dir / "v6_alf_tage", "v6_alf_q3_tage")
    ref_open, _ = _load_arm(v6_dir / "v6_alf_openloop", "v6_alf_q3_openloop_prune")
    ref_pq3, _ = _load_arm(v5_dir / "v5_alf_pq3", "v5_alf_online_pruned_q3")
    ref_mb, _ = _load_arm(v6_ab_dir / "v6_alf_ab_mode_b", "v6_alf_q3_tage_mode_b")
    ref_nc8, _ = _load_arm(v6_ab_dir / "v6_alf_ab_no_c8", "v6_alf_q3_tage_no_c8")
    ref_nidle, _ = _load_arm(v6_ab_dir / "v6_alf_ab_no_idle", "v6_alf_q3_tage_no_idle")

    all_arms = {
        # Cur dir workers
        "v6_alf_q3_tage_no_margin": cur_dir / "v6_alf_ab_no_margin",
        "v6_alf_q3_tage_no_asym": cur_dir / "v6_alf_ab_no_asym",
        "v6_alf_q3_tage_global_decay": cur_dir / "v6_alf_ab_global_decay",
        "v6_alf_q3_tage_no_cap": cur_dir / "v6_alf_ab_no_cap",
        "v6_alf_ext_react": cur_dir / "v6_alf_ext_react",
        "v6_alf_ext_rb": cur_dir / "v6_alf_ext_rb",
        "v6_alf_ext_admem": cur_dir / "v6_alf_ext_admem",
        "v6_alf_s2_react": cur_dir / "v6_alf_s2_react",
        "v6_alf_s2_pq3": cur_dir / "v6_alf_s2_pq3",
        "v6_alf_s2_openloop": cur_dir / "v6_alf_s2_openloop",
        "v6_alf_s2_tage": cur_dir / "v6_alf_s2_tage",
        "v6_alf_s2_mode_b": cur_dir / "v6_alf_s2_mode_b",
        "v6_alf_s2_rb": cur_dir / "v6_alf_s2_rb",
        "v6_alf_s2_admem": cur_dir / "v6_alf_s2_admem",
        "v6_alf_s3_react": cur_dir / "v6_alf_s3_react",
        "v6_alf_s3_pq3": cur_dir / "v6_alf_s3_pq3",
        "v6_alf_s3_openloop": cur_dir / "v6_alf_s3_openloop",
        "v6_alf_s3_tage": cur_dir / "v6_alf_s3_tage",
        "v6_alf_s3_mode_b": cur_dir / "v6_alf_s3_mode_b",
    }

    loaded: dict[str, tuple[dict[str, dict[str, Any]], int]] = {
        "v6_alf_q3_tage": (ref_tage, 0),
        "v6_alf_q3_openloop_prune": (ref_open, 0),
        "v5_alf_online_pruned_q3": (ref_pq3, 0),
        "v6_alf_q3_tage_mode_b": (ref_mb, 0),
        "v6_alf_q3_tage_no_c8": (ref_nc8, 0),
        "v6_alf_q3_tage_no_idle": (ref_nidle, 0),
    }
    for arm, dpath in all_arms.items():
        loaded[arm] = _load_arm(dpath, arm)

    md = [
        f"# ALFWorld-134 P1 Summary (`{args.run_tag}`)\n",
        "| Arm | N | SR | `#Steps` | `#Calls (act+ovh)` | `pair_cos` | `quar/evict` | `Mtok` | `errs` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    payload: dict[str, Any] = {"run_tag": args.run_tag, "arms": {}, "contrasts": {}, "multiseed": {}}
    ref_sr = _arm_stats(ref_tage, 0)["sr"] if ref_tage else None

    for arm, (rmap, errs) in loaded.items():
        st = _arm_stats(rmap, errs)
        if not st:
            continue
        payload["arms"][arm] = st
        pc_s = f"{st['pair_cos']:.3f}" if st["pair_cos"] is not None else "-"
        md.append(
            f"| `{arm}` | {st['n']} | **{st['sr']:.1f}%** | {st['steps']:.2f} | "
            f"{st['tot_calls']:.1f} ({st['act_calls']:.1f}+{st['ovh_calls']:.1f}) | {pc_s} | {st['quar']} | {st['tot_mtok']:.2f} | {st['errs']} |"
        )

    # Paired McNemar on Seed 1 vs Full TAGE
    seed1_new = [
        "v6_alf_q3_tage_no_margin", "v6_alf_q3_tage_no_asym",
        "v6_alf_q3_tage_global_decay", "v6_alf_q3_tage_no_cap",
        "v6_alf_ext_react", "v6_alf_ext_rb", "v6_alf_ext_admem",
    ]
    contrasts = []
    for arm in seed1_new:
        amap = loaded[arm][0]
        ks = sorted(set(amap) & set(ref_tage))
        if not ks:
            continue
        plus = sum(1 for k in ks if amap[k]["correct"] and not ref_tage[k]["correct"])
        minus = sum(1 for k in ks if ref_tage[k]["correct"] and not amap[k]["correct"])
        p = exact_mcnemar_p(plus, minus)
        dpp = 100.0 * (plus - minus) / len(ks)
        payload["contrasts"][f"{arm}_vs_tage"] = {"n": len(ks), "plus": plus, "minus": minus, "d_pp": round(dpp, 2), "p": p}
        contrasts.append(f"| `{arm}` vs `v6_alf_q3_tage` | {len(ks)} | {dpp:+.1f} | +{plus}/-{minus} | {p:.4g} |")
    if contrasts:
        md.extend(["\n## Seed-1 Exact McNemar vs `v6_alf_q3_tage`\n", "| Contrast | N | Δpp | +/- | exact p |", "|---|---:|---:|---|---:|", *contrasts])

    # Multi-seed aggregation
    groups = {
        "ReAct": ["v6_alf_ext_react", "v6_alf_s2_react", "v6_alf_s3_react"],
        "Pruned-HS (Q3)": ["v5_alf_online_pruned_q3", "v6_alf_s2_pq3", "v6_alf_s3_pq3"],
        "Outcome-only (OpenLoop)": ["v6_alf_q3_openloop_prune", "v6_alf_s2_openloop", "v6_alf_s3_openloop"],
        "ReasoningBank": ["v6_alf_ext_rb", "v6_alf_s2_rb"],
        "AdMem (Noisy-OR)": ["v6_alf_ext_admem", "v6_alf_s2_admem"],
        "TAGE Mode A": ["v6_alf_q3_tage", "v6_alf_s2_tage", "v6_alf_s3_tage"],
        "TAGE Mode B": ["v6_alf_q3_tage_mode_b", "v6_alf_s2_mode_b", "v6_alf_s3_mode_b"],
    }
    ms_rows = []
    for label, arms_list in groups.items():
        srs = [payload["arms"][a]["sr"] for a in arms_list if a in payload["arms"]]
        if len(srs) >= 2:
            m, sd = _mean(srs), _std(srs)
            payload["multiseed"][label] = {"seeds": srs, "mean": round(m, 2), "std": round(sd, 2)}
            s_txt = " / ".join(f"{x:.1f}%" for x in srs)
            ms_rows.append(f"| {label} | {len(srs)} | {s_txt} | **{m:.2f}% ± {sd:.2f}%** |")
    if ms_rows:
        md.extend(["\n## Multi-Seed Task-Order Summary\n", "| Method | Seeds | Per-seed SR | Mean ± SD |", "|---|---:|---|---:|", *ms_rows])

    text = "\n".join(md) + "\n"
    cur_dir.mkdir(parents=True, exist_ok=True)
    (cur_dir / "v6_p1_alf_summary.md").write_text(text, encoding="utf-8")
    (cur_dir / "v6_p1_alf_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
