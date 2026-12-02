#!/usr/bin/env python3
"""汇总 MobileManiBench main WAM 验证集闭环结果。"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


TERMINAL_REPORT_STATUSES = {"passed", "safety_rejected", "failed"}


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def episode_metadata(dataset_root: Path) -> dict[int, dict[str, Any]]:
    meta = dataset_root / "meta"
    episodes: dict[int, dict[str, Any]] = {}
    with (meta / "episodes.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            episodes[int(row["episode_index"])] = row
    with (meta / "source_episodes.jsonl").open("r", encoding="utf-8") as handle:
        for line in handle:
            source = json.loads(line)
            index = int(source["episode_index"])
            if index not in episodes:
                continue
            taxonomy = source["source_taxonomy"]
            episodes[index].update(
                asset_type=str(taxonomy["asset_type"]),
                object_group=str(taxonomy["object_group"]),
                object_id=next(
                    (
                        str(value).split("-joint_", maxsplit=1)[0]
                        for value in reversed(taxonomy.get("object_path_parts", []))
                        if "-joint_" in str(value)
                    ),
                    "unknown",
                ),
            )
    return episodes


def select_episodes(
    dataset_root: Path,
    split: str,
    tasks: Iterable[str] = (),
    explicit_indices: Iterable[int] = (),
    max_episodes: int | None = None,
) -> list[dict[str, Any]]:
    manifest = read_json(dataset_root / "meta/plan_splits.json")
    if split not in manifest["splits"]:
        raise KeyError(f"split {split!r} 不存在")
    split_indices = [
        int(value) for value in manifest["splits"][split]["episode_indices"]
    ]
    explicit = {int(value) for value in explicit_indices}
    if explicit:
        missing = sorted(explicit.difference(split_indices))
        if missing:
            raise ValueError(f"指定 episode 不属于 {split} split: {missing}")
        split_indices = [value for value in split_indices if value in explicit]
    metadata = episode_metadata(dataset_root)
    task_filter = {value.strip().lower() for value in tasks if value.strip()}
    selected = []
    for index in split_indices:
        row = dict(metadata[index])
        task = str((row.get("tasks") or ["unknown"])[0])
        row["task"] = task
        if task_filter and task.lower() not in task_filter:
            continue
        selected.append(row)
    selected.sort(key=lambda row: int(row["episode_index"]))
    if max_episodes is not None:
        selected = selected[: int(max_episodes)]
    return selected


def report_path(output_root: Path, episode_index: int) -> Path:
    return output_root / f"episode_{episode_index:06d}" / "minival_report.json"


def classify_report(report: dict[str, Any] | None) -> str:
    if report is None:
        return "missing"
    status = str(report.get("status", "unknown"))
    if status == "passed":
        return "success" if bool(report.get("task_success")) else "task_failure"
    if status == "safety_rejected":
        return "safety_rejected"
    if status == "running":
        return "incomplete"
    return "system_error"


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = fraction * (len(ordered) - 1)
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    alpha = position - lower
    return float((1.0 - alpha) * ordered[lower] + alpha * ordered[upper])


def bootstrap_success_interval(
    outcomes: list[int], *, seed: int = 0, samples: int = 10_000
) -> list[float] | None:
    if not outcomes:
        return None
    generator = random.Random(seed)
    rates = []
    count = len(outcomes)
    for _ in range(samples):
        rates.append(
            sum(outcomes[generator.randrange(count)] for _ in range(count)) / count
        )
    rates.sort()
    return [rates[int(0.025 * (samples - 1))], rates[int(0.975 * (samples - 1))]]


def summarize(
    dataset_root: Path,
    output_root: Path,
    *,
    split: str = "val",
    tasks: Iterable[str] = (),
    explicit_indices: Iterable[int] = (),
    max_episodes: int | None = None,
) -> dict[str, Any]:
    selected = select_episodes(
        dataset_root,
        split,
        tasks=tasks,
        explicit_indices=explicit_indices,
        max_episodes=max_episodes,
    )
    rows: list[dict[str, Any]] = []
    all_latencies: list[float] = []
    per_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for metadata in selected:
        index = int(metadata["episode_index"])
        path = report_path(output_root, index)
        report = None
        parse_error = None
        if path.is_file():
            try:
                report = read_json(path)
            except Exception as error:  # 汇总不能被单个损坏文件中断。
                parse_error = f"{type(error).__name__}: {error}"
        outcome = classify_report(report)
        plan_path = path.parent / "plans.json"
        latencies: list[float] = []
        if plan_path.is_file():
            try:
                latencies = [
                    float(row["wall_latency_s"])
                    for row in read_json(plan_path)
                    if row.get("wall_latency_s") is not None
                ]
            except Exception as error:
                parse_error = parse_error or f"plans: {type(error).__name__}: {error}"
        all_latencies.extend(latencies)
        row = {
            "episode_index": index,
            "task": metadata["task"],
            "asset_type": metadata.get("asset_type"),
            "object_group": metadata.get("object_group"),
            "object_id": metadata.get("object_id"),
            "length": int(metadata.get("length", 0)),
            "outcome": outcome,
            "report_status": None if report is None else report.get("status"),
            "task_success": bool(report and report.get("task_success")),
            "plan_count": None if report is None else report.get("plan_count"),
            "control_tick_count": None
            if report is None
            else report.get("control_tick_count"),
            "success_control_tick": None
            if report is None
            else report.get("success_control_tick"),
            "mean_plan_latency_s": statistics.mean(latencies) if latencies else None,
            "errors": [] if report is None else report.get("errors", []),
            "parse_error": parse_error,
            "report": str(path),
        }
        rows.append(row)
        per_task[row["task"]].append(row)

    def metrics(group: list[dict[str, Any]]) -> dict[str, Any]:
        counts = Counter(row["outcome"] for row in group)
        success = counts["success"]
        selected_count = len(group)
        valid = success + counts["task_failure"] + counts["safety_rejected"]
        outcomes = [1 if row["outcome"] == "success" else 0 for row in group]
        return {
            "selected": selected_count,
            "completed": sum(
                counts[name]
                for name in ("success", "task_failure", "safety_rejected", "system_error")
            ),
            "success": success,
            "task_failure": counts["task_failure"],
            "safety_rejected": counts["safety_rejected"],
            "system_error": counts["system_error"],
            "incomplete": counts["incomplete"],
            "missing": counts["missing"],
            "coverage": (
                (selected_count - counts["missing"] - counts["incomplete"])
                / selected_count
                if selected_count
                else 0.0
            ),
            "conservative_success_rate": success / selected_count if selected_count else 0.0,
            "valid_run_success_rate": success / valid if valid else None,
            "bootstrap_95_ci": bootstrap_success_interval(outcomes),
        }

    summary = {
        "schema_version": 1,
        "split": split,
        "dataset_root": str(dataset_root),
        "output_root": str(output_root),
        "overall": metrics(rows),
        "per_task": {task: metrics(group) for task, group in sorted(per_task.items())},
        "latency": {
            "count": len(all_latencies),
            "mean_s": statistics.mean(all_latencies) if all_latencies else None,
            "median_s": statistics.median(all_latencies) if all_latencies else None,
            "p95_s": percentile(all_latencies, 0.95),
            "max_s": max(all_latencies) if all_latencies else None,
        },
        "episodes": rows,
    }
    atomic_json(output_root / "summary.json", summary)
    failures = [row for row in rows if row["outcome"] != "success"]
    atomic_json(output_root / "failure_cases.json", failures)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--episode-index", action="append", type=int, default=[])
    parser.add_argument("--max-episodes", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = summarize(
        args.dataset_root.expanduser().resolve(),
        args.output_root.expanduser().resolve(),
        split=args.split,
        tasks=args.task,
        explicit_indices=args.episode_index,
        max_episodes=args.max_episodes,
    )
    overall = summary["overall"]
    print(
        "[summary] "
        f"success={overall['success']}/{overall['selected']} "
        f"rate={overall['conservative_success_rate']:.4f} "
        f"coverage={overall['coverage']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
