#!/usr/bin/env python3
"""Summarize Stage-2 (v6) TAGE-Skill v2 closed-loop results (Table B + diagnostics)."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from run_v6_tage_alf import V6_ALF_ALL_ARMS, V6_ALF_WORKERS
from run_v6_tage_ws import V6_WS_ALL_ARMS, V6_WS_WORKERS


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n))


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _load_jsonl(path: Path) -> tuple[dict[str, dict[str, Any]], int, int, int]:
    rows: dict[str, dict[str, Any]] = {}
    errs = rt_act = rt_ovh = 0
    if not path.is_file():
        return rows, errs, rt_act, rt_ovh
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        rt_act += int(obj.get("actor_reasoning_tokens") or 0)
        rt_ovh += int(obj.get("overhead_reasoning_tokens") or 0)
        if obj.get("status") == "success":
            rows[str(obj["task_id"])] = obj
        else:
            errs += 1
    return rows, errs, rt_act, rt_ovh


def _find_alf_worker(arm: str) -> str:
    for wk, (a, _) in V6_ALF_WORKERS.items():
        if a == arm:
            return wk
    raise KeyError(arm)


def _find_ws_worker(arm: str) -> str:
    for wk, (a, _) in V6_WS_WORKERS.items():
        if a == arm:
            return wk
    raise KeyError(arm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize Stage-2 (v6) TAGE-Skill v2 run")
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args()

    run_dir = Path("/root/ww/hyperskill_probes/runs") / args.run_tag
    md: list[str] = [f"# Stage-2 (v6) TAGE-Skill v2 Summary (`{args.run_tag}`)\n"]
    payload: dict[str, Any] = {"run_tag": args.run_tag, "alfworld": {}, "webshop": {}, "contrasts": {}}

    # ALFWorld-134 Online
    md.append("## ALFWorld-134 Online Evolution (`K=8`, from empty store)\n")
    md.append("> Verified baselines: `v2_base=78.0%` | `v5_alf_online_hs_full=85.1% (pick_heat=52.2%, look=100.0%, pair_cos=0.395, ovh=2.6c)` | `v5_alf_online_pruned_q3=85.1% (pick_heat=39.1%, look=94.4%, pair_cos=0.721, ovh=1.0c)`\n")
    md.append("| Arm | N | SR | `#Steps` | `#Calls (act+ovh)` | `pick_heat` / `look_obj` | `pair_cos (>=0.7)` | Q1→Q4 `pair_cos` | `quarantined` | `ovh_c/ep` (`tage_c`) | `diff_ep%` | `err/rt` |")
    md.append("|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|---:|")

    alf_raw: dict[str, dict[str, dict[str, Any]]] = {}
    for arm in V6_ALF_ALL_ARMS:
        wk = _find_alf_worker(arm)
        rmap, errs, rta, rto = _load_jsonl(run_dir / wk / f"{arm}__r1.jsonl")
        alf_raw[arm] = rmap
        rows = sorted(rmap.values(), key=lambda r: int(r["task_idx"]))
        if not rows:
            continue
        sr = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in rows])
        ph = [1.0 if r["correct"] else 0.0 for r in rows if r["family"] == "pick_heat_then_place_in_recep"]
        lo = [1.0 if r["correct"] else 0.0 for r in rows if r["family"] == "look_at_obj_in_light"]
        ph_s = f"{100*_mean(ph):.1f}% ({len(ph)})" if ph else "-"
        lo_s = f"{100*_mean(lo):.1f}% ({len(lo)})" if lo else "-"
        pcs = [float(r["pair_cos_mean"]) for r in rows if r.get("pair_cos_mean") is not None]
        pc70 = [float(r["pair_cos_ge70"]) for r in rows if r.get("pair_cos_ge70") is not None]
        pc_s = f"{_mean(pcs):.3f} ({100*_mean(pc70):.1f}%)" if pcs else "-"
        q_pcs = []
        for a, b in ((0, 33), (34, 66), (67, 99), (100, 133)):
            sub = [float(r["pair_cos_mean"]) for r in rows if a <= int(r["task_idx"]) <= b and r.get("pair_cos_mean") is not None]
            q_pcs.append(f"{_mean(sub):.2f}" if sub else "-")
        n_quar = int(rows[-1].get("n_quarantined_ledger") or 0)
        m_steps = _mean([float(r.get("steps") or 0) for r in rows])
        act_c = _mean([float(r.get("actor_llm_calls") or 0) for r in rows])
        ovh_c = _mean([float(r.get("overhead_llm_calls") or 0) for r in rows])
        tot_c = _mean([float(r.get("total_llm_calls") if r.get("total_llm_calls") is not None else (float(r.get("actor_llm_calls") or 0) + float(r.get("overhead_llm_calls") or 0))) for r in rows])
        tage_c = _mean([float(r.get("tage_calls") or 0) for r in rows])
        diff_pct = 100.0 * _mean([1.0 if int(r.get("tage_diff_steps") or 0) > 0 else 0.0 for r in rows])
        payload["alfworld"][arm] = {
            "n": len(rows), "sr": sr, "mean_steps": m_steps,
            "mean_actor_calls": act_c, "mean_total_calls": tot_c,
            "n_quarantined": n_quar,
            "pair_cos": _mean(pcs) if pcs else None, "ovh_c": ovh_c, "tage_c": tage_c,
            "diff_ep_pct": diff_pct, "errs": errs, "rt": rta + rto,
        }
        md.append(
            f"| `{arm}` | {len(rows)} | **{sr:.1f}%** | {m_steps:.2f} | {tot_c:.1f} ({act_c:.1f}+{ovh_c:.1f}) | {ph_s} / {lo_s} | {pc_s} | "
            f"{'→'.join(q_pcs)} | {n_quar} | {ovh_c:.1f} ({tage_c:.1f}) | {diff_pct:.1f}% | {errs}/{rta}+{rto} |"
        )

    # ALFWorld paired contrast vs openloop + vs v5_alf_online_pruned_q3 if present
    v5_pq3_path = Path("/root/ww/hyperskill_probes/runs/colab_v5_dual_pro6000/v5_alf_pq3/v5_alf_online_pruned_q3__r1.jsonl")
    v5_pq3, _, _, _ = _load_jsonl(v5_pq3_path)
    md.append("\n### ALFWorld Paired Contrasts\n")
    md.append("| Contrast | N | Δpp | +/− | exact McNemar p |")
    md.append("|---|---:|---:|---|---:|")
    pairs = [("v6_alf_q3_tage", alf_raw.get("v6_alf_q3_tage", {}), "v6_alf_q3_openloop_prune", alf_raw.get("v6_alf_q3_openloop_prune", {}))]
    if v5_pq3:
        pairs.append(("v6_alf_q3_tage", alf_raw.get("v6_alf_q3_tage", {}), "v5_alf_online_pruned_q3", v5_pq3))
    for na, ra, nb, rb in pairs:
        keys = sorted(set(ra) & set(rb))
        if not keys:
            continue
        plus = sum(1 for k in keys if ra[k]["correct"] and not rb[k]["correct"])
        minus = sum(1 for k in keys if rb[k]["correct"] and not ra[k]["correct"])
        p = exact_mcnemar_p(plus, minus)
        dpp = 100.0 * (plus - minus) / len(keys)
        payload["contrasts"][f"{na}_vs_{nb}"] = {"n": len(keys), "plus": plus, "minus": minus, "d_pp": dpp, "p": p}
        md.append(f"| `{na}` vs `{nb}` | {len(keys)} | {dpp:+.1f} | +{plus}/-{minus} | {p:.4g} |")

    # WebShop-100 Raw Acid Test
    md.append("\n## WebShop-100 Raw Unfiltered Acid Test (`K=4`, `max_tokens=256`, NO `realsucc`, NO `MMR`)\n")
    md.append("> Verified baselines: `v5_ws_base_t256=32.5%/0.597 (bought=83.0%)` | `v5_ws_flat_k4_t256=32.0%/0.569 (bought=81.5%, zero_real=65.6%)` | `v5_ws_q3_k4_realsucc=29.0%/0.547 (sk_cos=0.857)` | `v5_ws_q3_k4_realsucc_mmr=33.0%/0.566 (sk_cos=0.571)`\n")
    md.append("| Arm | N (r1/r2) | mean SR / rew | `#Steps` | `#Calls (act+tage)` | `bought%` | `inv_eps%` | `zero_real_sk%` | `q3_sk cos` | `quar (zero_real prec)` | `tage_c/ep` | `diff_ep%` | `err/rt` |")
    md.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|")

    for arm in V6_WS_ALL_ARMS:
        wk = _find_ws_worker(arm)
        r1, e1, rt1, rto1 = _load_jsonl(run_dir / wk / f"{arm}__r1.jsonl")
        r2, e2, rt2, rto2 = _load_jsonl(run_dir / wk / f"{arm}__r2.jsonl")
        all_rows = list(r1.values()) + list(r2.values())
        if not all_rows:
            continue
        sr1 = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in r1.values()]) if r1 else 0.0
        rw1 = _mean([float(r["reward"]) for r in r1.values()]) if r1 else 0.0
        sr2 = 100.0 * _mean([1.0 if r["correct"] else 0.0 for r in r2.values()]) if r2 else 0.0
        rw2 = _mean([float(r["reward"]) for r in r2.values()]) if r2 else 0.0
        m_sr = 0.5 * (sr1 + sr2) if (r1 and r2) else sr1
        m_rw = 0.5 * (rw1 + rw2) if (r1 and r2) else rw1
        bought = 100.0 * _mean([1.0 if r.get("bought") else 0.0 for r in all_rows])
        inv = 100.0 * _mean([1.0 if int(r.get("invalid_actions") or 0) > 0 else 0.0 for r in all_rows])
        sk_tot = sk_zr = 0
        q3sk: list[float] = []
        for r in all_rows:
            rd = r.get("retrieval_debug") or {}
            for s in rd.get("skills_meta") or []:
                sk_tot += 1
                if s.get("prefix_real_succ", 1) == 0:
                    sk_zr += 1
            pc = rd.get("pair_cos_q3_sk") or {}
            if pc.get("mean") is not None:
                q3sk.append(float(pc["mean"]))
        q_rows = [r for r in all_rows if r.get("quarantined_id") is not None]
        q_sk_aud = [r["quarantined_was_zero_real_succ"] for r in q_rows if r.get("quarantined_was_zero_real_succ") is not None]
        q_prec = f"{100*_mean([1.0 if x else 0.0 for x in q_sk_aud]):.0f}% ({sum(1 for x in q_sk_aud if x)}/{len(q_sk_aud)})" if q_sk_aud else "-"
        m_steps = _mean([float(r.get("steps") or 0) for r in all_rows])
        act_c = _mean([float(r.get("actor_llm_calls") or 0) for r in all_rows])
        tage_c = _mean([float(r.get("tage_calls") or 0) for r in all_rows])
        tot_c = _mean([float(r.get("actor_llm_calls") or 0) + float(r.get("overhead_llm_calls") if r.get("overhead_llm_calls") is not None else float(r.get("tage_calls") or 0)) for r in all_rows])
        diff_p = 100.0 * _mean([1.0 if int(r.get("tage_diff_steps") or 0) > 0 else 0.0 for r in all_rows])
        payload["webshop"][arm] = {
            "n1": len(r1), "n2": len(r2), "mean_sr": m_sr, "mean_rew": m_rw,
            "mean_steps": m_steps, "mean_actor_calls": act_c, "mean_total_calls": tot_c,
            "bought_pct": bought, "inv_eps_pct": inv, "n_quar_events": len(q_rows),
            "zero_real_sk_pct": 100.0 * sk_zr / max(sk_tot, 1) if sk_tot else 0.0,
            "errs": e1 + e2, "rt": rt1 + rt2 + rto1 + rto2,
        }
        md.append(
            f"| `{arm}` | {len(r1)}/{len(r2)} | **{m_sr:.1f}% / {m_rw:.3f}** | {m_steps:.2f} | {tot_c:.1f} ({act_c:.1f}+{tage_c:.1f}) | {bought:.1f}% | {inv:.1f}% | "
            f"{100.0*sk_zr/max(sk_tot,1):.1f}% | {f'{_mean(q3sk):.3f}' if q3sk else '-'} | "
            f"{len(q_rows)} ({q_prec}) | {tage_c:.1f} | {diff_p:.1f}% | {e1+e2}/{rt1+rt2}+{rto1+rto2} |"
        )

    text = "\n".join(md) + "\n"
    (run_dir / "v6_summary.md").write_text(text, encoding="utf-8")
    (run_dir / "v6_summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
