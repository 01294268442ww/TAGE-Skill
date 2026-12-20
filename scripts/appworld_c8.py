"""AppWorld C8 grid, ordered split checks and per-worker train/dev handoff."""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

AW_MAX_TOKENS = 1024
C8_WORKERS = {
    "v7_aw_c8_000": 0.0,
    "v7_aw_c8_030": 0.3,
    "v7_aw_c8_040": 0.4,
    "v7_aw_c8_100": 1.0,
}
C8_MOCK_TASKS = 7  # exercise the gate after five cold-start tasks
C8_SPLITS = ("dev", "train_dev")
STATE_FILES = ("tage_ledger.json", "flat_store/flat_store.json", "flat_store/flat_vecs.npz")


def threshold(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise ValueError("C8 disagreement threshold must be in [0, 1]")
    return number


def train_dev_tasks(train: list[str], dev: list[str], mock: bool) -> dict[str, list[str]]:
    """Validate the complete installed split before taking any diagnostic prefix."""
    scenarios = set()
    for phase, ids, count in (("train", train, 90), ("dev", dev, 57)):
        groups = Counter(t.rsplit("_", 1)[0] for t in ids)
        if len(ids) != count or len(set(ids)) != count or set(groups.values()) != {3}:
            raise ValueError(f"Expected {count} unique {phase} tasks in triples")
        if scenarios.intersection(groups):
            raise ValueError("AppWorld train/dev scenario overlap")
        scenarios.update(groups)
    if mock:
        train, dev = train[:C8_MOCK_TASKS], dev[:3]
    return {"train": train, "dev": dev}


def order_hash(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def state_hash(folder: Path) -> str:
    # Fixed order and separate digests avoid ambiguous file boundaries.
    h = hashlib.sha256()
    for name in STATE_FILES:
        h.update(hashlib.sha256((folder / name).read_bytes()).digest())
    return h.hexdigest()


def check_phase(folder: Path, cfg: dict, ids: list[str], rows: list[dict], offset: int) -> None:
    """Check a resumable prefix, including its committed post-episode state."""
    if [r["task_id"] for r in rows] != ids[:len(rows)]:
        raise ValueError(f"{folder}: task order mismatch")
    for i, row in enumerate(rows):
        if (row["split"] != folder.name or row["split_idx"] != i or row["task_idx"] != offset + i
                or row["arm"] != cfg["worker"] or row["c8_diff_threshold"] != cfg["c8_diff_threshold"]
                or row["status"] != "success" or row["error"]):
            raise ValueError(f"{folder}: wrong phase, index or worker at {i}")
    if rows:
        if rows[-1]["state_sha256"] != state_hash(folder):
            raise ValueError(f"{folder}: saved state disagrees with last committed row")
    elif not offset and any((folder / name).exists() for name in STATE_FILES):
        raise ValueError(f"{folder}: expected an empty training state")


def handoff(worker: Path, cfg: dict, train_rows: list[dict], *, create: bool) -> str:
    """Publish an independent dev copy once. Never overwrite an evolving dev store."""
    train, dev = worker / "train", worker / "dev"
    n = cfg["phase_counts"]["train"]
    if len(train_rows) != n or train_rows[-1]["state_sha256"] != state_hash(train):
        raise ValueError("A complete, consistent train checkpoint is required before dev")
    digest = train_rows[-1]["state_sha256"]
    record = dict(worker=cfg["worker"], threshold=cfg["c8_diff_threshold"], episode_count=n,
                  state_sha256=digest, config_sha256=hashlib.sha256((worker / "run_config.json").read_bytes()).hexdigest(),
                  train_log_sha256=hashlib.sha256((train / (cfg["worker"] + "__r1.jsonl")).read_bytes()).hexdigest())
    if not dev.exists() and create:
        with TemporaryDirectory(dir=worker, prefix=".handoff-") as tmp:
            stage = Path(tmp) / "dev"
            (stage / "flat_store").mkdir(parents=True)
            for name in STATE_FILES:
                shutil.copyfile(train / name, stage / name)
            if state_hash(stage) != digest:
                raise ValueError("Incomplete train checkpoint copy")
            (stage / "handoff.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            stage.rename(dev)
    if json.loads((dev / "handoff.json").read_text()) != record:
        raise ValueError(f"{worker}: dev does not belong to this train checkpoint")
    return digest
