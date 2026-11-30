#!/usr/bin/env python3
"""Create a metadata-only MobileManiBench view for explicit episode IDs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def validation_ids(
    episode_ids: list[int], seed: int, validation_fraction: float
) -> set[int]:
    shuffled = np.asarray(sorted(episode_ids), dtype=np.int64)
    np.random.default_rng(seed).shuffle(shuffled)
    count = 0
    if validation_fraction > 0 and len(shuffled) > 1:
        count = max(1, int(round(len(shuffled) * validation_fraction)))
    return set(shuffled[:count].tolist())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--episode-ids", type=int, nargs="+", required=True)
    parser.add_argument("--source-split-seed", type=int, default=42)
    parser.add_argument("--source-validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--require-source-validation",
        action="store_true",
        help="Reject any selected episode outside the source validation split.",
    )
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    if output_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output_root}")

    episodes = read_jsonl(source_root / "meta/episodes.jsonl")
    source_episodes = read_jsonl(source_root / "meta/source_episodes.jsonl")
    source_manifests = read_jsonl(source_root / "meta/source_manifest.jsonl")
    episode_by_id = {int(row["episode_index"]): row for row in episodes}
    source_episode_by_id = {
        int(row["episode_index"]): row for row in source_episodes
    }
    source_manifest_by_id = {
        int(row["episode_index"]): row for row in source_manifests
    }
    all_ids = sorted(episode_by_id)
    selected_ids = list(dict.fromkeys(int(value) for value in args.episode_ids))
    missing = sorted(set(selected_ids) - set(all_ids))
    if missing:
        raise ValueError(f"Episode IDs absent from source metadata: {missing}")

    source_validation_ids = validation_ids(
        all_ids,
        args.source_split_seed,
        args.source_validation_fraction,
    )
    outside_validation = sorted(set(selected_ids) - source_validation_ids)
    if args.require_source_validation and outside_validation:
        raise ValueError(
            "Selected episodes outside source validation split: "
            f"{outside_validation}"
        )

    output_root.mkdir(parents=True)
    (output_root / "meta").mkdir()
    os.symlink(source_root / "data", output_root / "data", target_is_directory=True)
    os.symlink(
        source_root / "videos", output_root / "videos", target_is_directory=True
    )

    passthrough_meta = (
        "modality.json",
        "embodiment.json",
        "relative_stats_dreamzero.json",
        "tasks.jsonl",
        "robot_schema.json",
        "calibration.json",
        "extensions.json",
        "stats.json",
    )
    for name in passthrough_meta:
        source_path = source_root / "meta" / name
        if source_path.is_file():
            shutil.copy2(source_path, output_root / "meta" / name)

    write_jsonl(
        output_root / "meta/episodes.jsonl",
        (episode_by_id[episode_id] for episode_id in selected_ids),
    )
    write_jsonl(
        output_root / "meta/source_episodes.jsonl",
        (source_episode_by_id[episode_id] for episode_id in selected_ids),
    )
    write_jsonl(
        output_root / "meta/source_manifest.jsonl",
        (source_manifest_by_id[episode_id] for episode_id in selected_ids),
    )

    source_info = read_json(source_root / "meta/info.json")
    subset_info = dict(source_info)
    subset_info["total_episodes"] = len(selected_ids)
    subset_info["total_frames"] = sum(
        int(episode_by_id[episode_id]["length"]) for episode_id in selected_ids
    )
    subset_info["splits"] = {"train": selected_ids}
    subset_info["subset"] = {
        "source_root": str(source_root),
        "episode_ids": selected_ids,
        "source_split_seed": args.source_split_seed,
        "source_validation_fraction": args.source_validation_fraction,
        "all_selected_from_source_validation": not outside_validation,
        "data_and_videos": "absolute directory symlinks to source_root",
    }
    write_json(output_root / "meta/info.json", subset_info)

    selection_rows = []
    for episode_id in selected_ids:
        episode = episode_by_id[episode_id]
        selection_rows.append(
            {
                "episode_index": episode_id,
                "task": episode["tasks"][0],
                "length": int(episode["length"]),
                "source_relative_path": episode["source_relative_path"],
                "in_source_validation_split": episode_id
                in source_validation_ids,
            }
        )
    write_jsonl(output_root / "meta/diagnostic_selection.jsonl", selection_rows)
    write_json(
        output_root / "meta/plan_splits.json",
        {
            "version": 1,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "method": "explicit_episode_subset_from_runtime_validation_split",
            "source_dataset_root": str(source_root),
            "source_split_seed": args.source_split_seed,
            "source_validation_fraction": args.source_validation_fraction,
            "selected_episode_ids": selected_ids,
            "all_selected_from_source_validation": not outside_validation,
        },
    )
    (output_root / "SUBSET_README.md").write_text(
        "# VGGT decoder-only held-out diagnostic subset\n\n"
        f"- Source: `{source_root}`\n"
        f"- Episode IDs: `{selected_ids}`\n"
        f"- Source split: seed={args.source_split_seed}, "
        f"validation_fraction={args.source_validation_fraction}\n"
        f"- All selected from source validation: `{not outside_validation}`\n"
        "- `data/` and `videos/` are symlinks; media is not duplicated.\n",
        encoding="utf-8",
    )

    print(f"Wrote {len(selected_ids)} episodes to {output_root}")
    print(f"All selected from source validation: {not outside_validation}")
    for row in selection_rows:
        print(
            f"  {row['episode_index']}: {row['task']}, "
            f"{row['length']} frames"
        )


if __name__ == "__main__":
    main()
