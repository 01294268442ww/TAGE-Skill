#!/usr/bin/env python3
"""Validate the four AppWorld dev arms before publishing a sensitivity table."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from statistics import mean, median
from typing import Any

import appworld_c8 as c8


def check(condition: bool, detail: str) -> None:
    if not condition:
        raise ValueError(detail)


def read_phase(folder: Path, wk: str, ids: list[str], offset: int):
    lines = (folder / f"{wk}__r1.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines if line.strip()]
    check([r["task_id"] for r in rows] == ids, f"{folder}: incomplete or reordered ({len(rows)}/{len(ids)})")
    led = json.loads((folder / "tage_ledger.json").read_text())
    store = json.loads((folder / "flat_store" / "flat_store.json").read_text())
    check(led["episode_count"] == store["episode_count"] == offset + len(ids), f"{folder}: incomplete store")
    return rows, led, store


def check_inheritance(folder, before, after, old_store, new_store):
    import numpy as np

    check(before["params"] == after["params"], f"{folder}: ledger parameters changed")
    for field in ("anchor_rewards", "anchor_qvecs", "quarantine_log"):
        check(after[field][:len(before[field])] == before[field], f"{folder}: train {field} changed")
    for node_id, entry in before["entries"].items():
        current = after["entries"][node_id]
        if entry["status"] == "quarantined":
            check(current == entry, f"{folder}: quarantined train node changed")
        for field in ("retrieved_count", "disagree_count", "idle_count"):
            check(current[field] >= entry[field], f"{folder}: ledger counts reset")
    n = len(old_store["nodes"])
    check(new_store["nodes"][:n] == old_store["nodes"] and
          new_store["dedup_hits_total"] >= old_store["dedup_hits_total"], f"{folder}: store reset")
    with np.load(folder / "train/flat_store/flat_vecs.npz", allow_pickle=False) as a, \
         np.load(folder / "dev/flat_store/flat_vecs.npz", allow_pickle=False) as b:
        original, final = a["vecs"], b["vecs"]
        check(len(original) == n and len(final) == len(new_store["nodes"]) and
              (not n or np.array_equal(original, final[:n])), f"{folder}: train vectors changed")


def collect(run_dir: Path, dev: list[str], train: list[str] | None = None) -> dict[str, Any]:
    check(len(dev) == len(set(dev)) == 57, "Expected 57 unique dev tasks")
    warm = train is not None
    configs = []
    stats = []
    base = []
    for wk, tau in c8.C8_WORKERS.items():
        folder = run_dir / wk
        cfg = json.loads((folder / "run_config.json").read_text())
        check(cfg["split"] == ("train_dev" if warm else "dev"), f"{wk}: unexpected protocol")
        check(cfg["worker"] == cfg["arm"] == wk and cfg["c8_diff_threshold"] == tau
              and cfg["tage_mode"] == "logprob", f"{wk}: wrong worker/threshold/mode")
        mock = cfg["transport"] == "mock"
        check(mock or cfg["transport"] in ("direct", "stdio"), f"{wk}: unknown transport")
        train_rows = []
        if warm:
            phases = c8.train_dev_tasks(train, dev, mock)
            ids = phases["train"] + phases["dev"]
            check(cfg["dev_policy"] == "online_after_evaluation" and
                  cfg["phase_counts"] == {k: len(v) for k, v in phases.items()} and
                  cfg["phase_order_sha256"] == {k: c8.order_hash(v) for k, v in phases.items()},
                  f"{wk}: phase configuration mismatch")
            train_rows, before, old_store = read_phase(folder / "train", wk, phases["train"], 0)
            rows, led, store = read_phase(folder / "dev", wk, phases["dev"], len(train_rows))
            c8.check_phase(folder / "train", cfg, phases["train"], train_rows, 0)
            c8.check_phase(folder / "dev", cfg, phases["dev"], rows, len(train_rows))
            parent = c8.handoff(folder, cfg, train_rows, create=False)
            check(rows[0]["initial_state_sha256"] == parent, f"{wk}: wrong dev initial state")
            check_inheritance(folder, before, led, old_store, store)
        else:
            ids = dev
            rows, led, store = read_phase(folder, wk, dev[:c8.C8_MOCK_TASKS] if mock else dev, 0)
        check(cfg["n_tasks"] == len(ids) and cfg["order_sha256"] == c8.order_hash(ids),
              f"{wk}: task list changed")
        n = len(rows)
        pars = led["params"]
        check(pars["c8_diff_threshold"] == tau and pars["cold_start_eps"] == 5, f"{wk}: bad ledger config")
        fixed = {k: v for k, v in cfg.items() if k not in ("worker", "arm", "c8_diff_threshold")}
        fixed["ledger"] = {k: v for k, v in pars.items() if k != "c8_diff_threshold"}
        configs.append(fixed)
        check(fixed == configs[0], f"{wk}: non-threshold settings differ")
        anchors, goals = [], {}
        for i, row in enumerate(train_rows + rows):
            context = f"{wk} task {i+1}"
            check(row["task_idx"] == i and row["arm"] == wk and row["status"] == "success"
                  and not row["error"] and row["tage_mode"] == "vllm_prompt_logprobs", context)
            check(row["max_tokens"] == cfg["max_tokens"] and row["max_steps"] == cfg["max_steps"]
                  and row["model"] == cfg["model"] and row["c8_diff_threshold"] == tau, context)
            check(row["steps"] == row["actor_llm_calls"] and 0 < row["steps"] <= cfg["max_steps"]
                  and row["total_llm_calls"] == row["actor_llm_calls"] + row["overhead_llm_calls"], context)
            check(row["correct"] == (row["fail_count"] == 0) and row["pass_count"] + row["fail_count"] > 0,
                  context)
            check(0 <= row["tage_diff_steps"] <= row["steps"], context)
            rate = row["tage_diff_steps"] / row["steps"]
            admit = i < 5 or rate <= tau
            check(row["c8_diff_rate"] == rate and row["tage_anchor_added"] == admit, context)
            if admit:
                anchors.append(float(row["correct"]))
            check(row["tage_n_anchors"] == len(anchors), context)
            skipped = row["tage_diff_steps"] > 0 and row["tage_probed_steps"] == 0
            check((row["tage_skip_reason"] in ("low_margin", "missing_logprob")) == skipped, context)
            if i < len(train_rows):
                if i + 1 == len(train_rows):
                    check(anchors == before["anchor_rewards"] and len(anchors) == len(before["anchor_qvecs"]),
                          f"{wk}: inconsistent train anchor history")
                continue
            goals.setdefault(row["task_id"].rsplit("_", 1)[0], []).append(row["correct"])
        check(anchors == led["anchor_rewards"] and len(anchors) == len(led["anchor_qvecs"]),
              f"{wk}: ledger anchors disagree with episode history")
        if not mock:
            check(len(goals) == 19 and all(len(v) == 3 for v in goals.values()), f"{wk}: invalid scenarios")
        hits = [r["correct"] for r in rows]
        if tau == 0:
            base = hits
        stats.append(dict(
            threshold=tau, n=n, tgc_hits=sum(hits), sgc_hits=sum(all(v) for v in goals.values()),
            plus=sum(x and not y for x, y in zip(hits, base)), minus=sum(y and not x for x, y in zip(hits, base)),
            anchors=len(anchors), cap_count=sum(r["tage_r_ref"] == .95 for r in rows),
            median_ref=median(r["tage_r_ref"] for r in (rows if warm else rows[5:])),
            quarantine=sum(r["quarantined_id"] is not None for r in rows),
            steps=mean(r["steps"] for r in rows), calls=mean(r["total_llm_calls"] for r in rows),
            tokens=sum(r["total_tokens"] for r in rows), empty=sum(r["empty_code_actions"] for r in rows),
            low_margin=sum(r["tage_skip_reason"] == "low_margin" for r in rows),
            missing_logprob=sum(r["tage_skip_reason"] == "missing_logprob" for r in rows),
            failed_extractions=sum(not r["extraction_ok"] for r in rows),
        ))
        if warm:
            inherited = len(before["anchor_rewards"])
            stats[-1].update(train_anchors=inherited, dev_added=len(anchors) - inherited,
                             train_nodes=len(old_store["nodes"]), train_quarantined=len(before["quarantine_log"]))
        else:
            stats[-1]["post_warmup"] = len(anchors) - 5
    return {"run_tag": run_dir.name, "config": configs[0], "arms": stats}


def render(report: dict[str, Any]) -> str:
    cfg = report["config"]
    check(cfg["transport"] != "mock" and all(s["n"] == 57 for s in report["arms"]),
          "No result table for mock or partial runs")
    warm = cfg["split"] == "train_dev"
    protocol = "train → dev" if warm else "dev"
    anchor_title = "训练结束锚点 | dev 新增" if warm else "总锚点 | 冷启动后新增"
    lines = [
        f"# AppWorld {protocol} · C8 分歧率阈值敏感性",
        "",
        f"运行 `{report['run_tag']}`，模型 `{cfg['model']}`，嵌入 `{cfg['embed_model']}`。"
        f"各组独立空库，按相同顺序各跑一次。每题最多 {cfg['max_steps']} 步，"
        f"动作上限 {cfg['max_tokens']} tokens，检索 K = {cfg['top_k']}。",
        "",
        f"| 阈值 | TGC | SGC | 较 0 独赢/独输 | {anchor_title} | 触顶题数 | 参考值中位数 | 每题步数 | 每题调用 | 百万 tokens |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in report["arms"]:
        start, added = (r["train_anchors"], r["dev_added"]) if warm else (r["anchors"], r["post_warmup"])
        wins = f"{r['plus']}/{r['minus']}" if r["threshold"] else "—"
        lines.append(f"| {r['threshold']:.1f} | {r['tgc_hits']}/57 ({r['tgc_hits']/57:.1%}) "
                     f"| {r['sgc_hits']}/19 ({r['sgc_hits']/19:.1%}) | {wins} | {start} "
                     f"| {added} | {r['cap_count']} | {r['median_ref']:.4f} "
                     f"| {r['steps']:.2f} | {r['calls']:.2f} | {r['tokens']/1e6:.2f} |")
    if warm:
        note = ("四组分别从空库完成 90 道 train，仅训练开头 5 题无条件写入锚点。"
                "dev 完整继承各自训练终态，每题评分后继续更新。除训练结束锚点外，"
                "表内统计均限于 57 道 dev（19 个场景），含 dev 前 5 题。")
    else:
        note = ("前 5 题无条件写入，之后分歧步数除以总步数不超过阈值时写入。"
                "参考值中位数统计第 6 至 57 题，触顶题数统计全部 57 题。")
    lines += ["", note + "阈值 1 保留逐条归因。",
              "", "| 阈值 | 隔离数 | 空代码步数 | 低 margin 跳过 | 缺失 logprob 跳过 | 提取失败 |",
              "|---:|---:|---:|---:|---:|---:|"]
    for r in report["arms"]:
        lines.append(f"| {r['threshold']:.1f} | {r['quarantine']} | {r['empty']} | {r['low_margin']} "
                     f"| {r['missing_logprob']} | {r['failed_extractions']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-tag", required=True)
    args = parser.parse_args()
    run_dir = Path(__file__).resolve().parent / "runs" / args.run_tag
    root = Path(os.environ.get("APPWORLD_ROOT", "/root/ww/appworld_data"))
    dev = (root / "data" / "datasets" / "dev.txt").read_text().splitlines()
    first = json.loads((run_dir / next(iter(c8.C8_WORKERS)) / "run_config.json").read_text())
    warm = first["split"] == "train_dev"
    train = (root / "data" / "datasets" / "train.txt").read_text().splitlines() if warm else None
    result = collect(run_dir, dev, train)
    if result["config"]["transport"] == "mock":
        print(f"PASS: four mock arms ({first['split']}). No benchmark table generated.")
        return
    md = render(result)
    stem = "v7_aw_c8_train_dev_sensitivity" if warm else "v7_aw_c8_sensitivity"
    for ext, text in (("json", json.dumps(result, indent=2, ensure_ascii=False) + "\n"), ("md", md)):
        dest = run_dir / f"{stem}.{ext}"
        tmp = dest.with_suffix(f".{ext}.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(dest)
    print(md)


if __name__ == "__main__":
    main()
