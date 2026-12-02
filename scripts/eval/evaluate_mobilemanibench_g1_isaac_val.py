#!/usr/bin/env python3
"""批量运行 main WAM 在 MobileManiBench split 上的 Isaac 闭环评估。"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from summarize_mobilemanibench_g1_isaac_val import (
    TERMINAL_REPORT_STATUSES,
    atomic_json,
    classify_report,
    read_json,
    report_path,
    select_episodes,
    summarize,
)


SCRIPT_ROOT = Path(__file__).resolve().parent
DEFAULT_CLIENT = SCRIPT_ROOT / "run_mobilemanibench_g1_isaac_main_client.sh"
REQUIRED_VIDEO_KEYS = ("observation.images.head", "observation.images.wrist")
INFRASTRUCTURE_FAILURE_MARKERS = (
    "没有可用的 main WAM 服务",
    "MiB，低于",
    "Isaac 容器",
    "is not running",
    "No such container",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def server_reachable(host: str, port: int, timeout_s: float = 3.0) -> bool:
    """完成真实 WebSocket 握手，避免用裸 TCP 探针污染服务端错误日志。"""

    try:
        from websockets.sync.client import connect

        websocket = connect(
            f"ws://{host}:{port}",
            compression=None,
            max_size=None,
            open_timeout=timeout_s,
        )
        try:
            websocket.recv(timeout=timeout_s)
        finally:
            websocket.close()
        return True
    except Exception:
        return False


def matching_container_process_ids(
    ps_output: str,
    *,
    output_root: Path,
    episode_index: int,
) -> list[int]:
    """从容器 ps 输出中找到某次 episode 遗留的 Isaac/conda 进程。"""

    markers = (
        "run_mobilemanibench_g1_isaac_main.py",
        f"--episode-index {episode_index}",
        f"--output-dir {output_root}",
    )
    pids: list[int] = []
    for line in ps_output.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) != 2 or not fields[0].isdigit():
            continue
        if all(marker in fields[1] for marker in markers):
            pids.append(int(fields[0]))
    return sorted(set(pids))


def container_episode_process_ids(
    container_name: str,
    output_root: Path,
    episode_index: int,
) -> list[int]:
    result = subprocess.run(
        ["docker", "exec", container_name, "ps", "-eo", "pid=,args="],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return []
    return matching_container_process_ids(
        result.stdout,
        output_root=output_root,
        episode_index=episode_index,
    )


def terminate_container_episode_processes(
    container_name: str,
    output_root: Path,
    episode_index: int,
    *,
    grace_s: float = 5.0,
) -> list[int]:
    """清理 subprocess 超时后仍留在 docker exec 容器中的 Isaac 进程。"""

    found = container_episode_process_ids(container_name, output_root, episode_index)
    if not found:
        return []
    subprocess.run(
        ["docker", "exec", container_name, "/bin/kill", "-TERM", *map(str, found)],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + grace_s
    remaining = found
    while remaining and time.monotonic() < deadline:
        time.sleep(0.25)
        remaining = container_episode_process_ids(
            container_name, output_root, episode_index
        )
    if remaining:
        subprocess.run(
            [
                "docker",
                "exec",
                container_name,
                "/bin/kill",
                "-KILL",
                *map(str, remaining),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(
        f"[cleanup] episode={episode_index} 已清理容器残留进程: {found}",
        flush=True,
    )
    return found


def infrastructure_failure(log_text: str) -> str | None:
    normalized = log_text.casefold()
    for marker in INFRASTRUCTURE_FAILURE_MARKERS:
        if marker.casefold() in normalized:
            return marker
    return None


def stratified_limit(
    episodes: list[dict[str, Any]], per_task: int | None
) -> list[dict[str, Any]]:
    if per_task is None:
        return episodes
    counts: Counter[str] = Counter()
    selected = []
    for episode in episodes:
        task = str(episode["task"])
        if counts[task] >= per_task:
            continue
        selected.append(episode)
        counts[task] += 1
    return selected


def required_episode_files(dataset_root: Path, episode_index: int) -> list[Path]:
    """返回闭环恢复 frame 0 所需的 parquet 与两路 RGB 视频。"""

    chunk = f"chunk-{episode_index // 1000:03d}"
    filename = f"episode_{episode_index:06d}"
    required = [dataset_root / "data" / chunk / f"{filename}.parquet"]
    required.extend(
        dataset_root / "videos" / chunk / key / f"{filename}.mp4"
        for key in REQUIRED_VIDEO_KEYS
    )
    return required


def missing_episode_files(
    dataset_root: Path, episodes: list[dict[str, Any]]
) -> dict[int, list[str]]:
    missing: dict[int, list[str]] = {}
    for episode in episodes:
        index = int(episode["episode_index"])
        absent = [str(path) for path in required_episode_files(dataset_root, index) if not path.is_file()]
        if absent:
            missing[index] = absent
    return missing


def max_plans_for_episode(
    episode_length: int,
    *,
    control_fps: float,
    execute_ticks: int,
    grace_seconds: float,
    max_seconds: float,
) -> tuple[int, int]:
    grace_ticks = int(math.ceil(grace_seconds * control_fps))
    hard_limit = int(math.ceil(max_seconds * control_fps))
    budget_ticks = min(hard_limit, int(episode_length) + grace_ticks)
    return max(1, int(math.ceil(budget_ticks / execute_ticks))), budget_ticks


def cap_episode_budget(
    plans: int,
    budget_ticks: int,
    *,
    max_plans: int | None,
    execute_ticks: int,
) -> tuple[int, int]:
    """为冒烟测试限制计划数；正式评估不传 max_plans。"""

    if max_plans is None:
        return plans, budget_ticks
    capped_plans = min(plans, max_plans)
    return capped_plans, min(budget_ticks, capped_plans * execute_ticks)


def load_terminal_report(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        report = read_json(path)
    except Exception:
        return None
    return report if str(report.get("status")) in TERMINAL_REPORT_STATUSES else None


def mark_batch_failure(
    path: Path, episode_index: int, message: str, return_code: int | None
) -> None:
    report: dict[str, Any] = {}
    if path.is_file():
        try:
            report = read_json(path)
        except Exception:
            report = {}
    errors = list(report.get("errors", []))
    errors.append(message)
    report.update(
        status="failed",
        episode_index=episode_index,
        task_success=False,
        errors=errors,
        batch_return_code=return_code,
    )
    atomic_json(path, report)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path(
            "/data/yihao/codes/MobileManiBench/datasets/"
            "MobileManipVLA_dreamzero_g1_5tasks/g1"
        ),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--episode-index", action="append", type=int, default=[])
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument(
        "--episodes-per-task",
        type=int,
        help="调试时每个任务取前N条；完整评估不要设置。",
    )
    parser.add_argument("--client-script", type=Path, default=DEFAULT_CLIENT)
    parser.add_argument("--container-name", default="lyh-wam")
    parser.add_argument("--wam-host", default="127.0.0.1")
    parser.add_argument("--wam-port", type=int, default=8000)
    parser.add_argument(
        "--wam-backend", choices=("websocket", "gt", "mock"), default="websocket"
    )
    parser.add_argument("--isaac-gpu", type=int, required=True)
    parser.add_argument("--isaac-min-free-mib", type=int, default=8000)
    parser.add_argument("--execute-ticks", type=int, default=4)
    parser.add_argument(
        "--max-plans-per-episode",
        type=int,
        help="仅用于短冒烟测试；完整评估不要设置。",
    )
    parser.add_argument("--grace-seconds", type=float, default=2.0)
    parser.add_argument("--max-control-seconds", type=float, default=12.0)
    parser.add_argument("--episode-timeout-s", type=float, default=3600.0)
    parser.add_argument("--max-retries", type=int, default=1)
    parser.add_argument(
        "--safety-mode", choices=("strict", "unrestricted"), default="unrestricted"
    )
    parser.add_argument(
        "--controller-mode", choices=("smooth", "raw"), default="smooth"
    )
    parser.add_argument("--record-video", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--rerun-task-failures", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--allow-missing-data",
        action="store_true",
        help="仅用于检查元数据；正式闭环评估不应启用。",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    client_script = args.client_script.expanduser().resolve()
    if not client_script.is_file():
        raise FileNotFoundError(client_script)
    if not 1 <= args.execute_ticks <= 24:
        raise ValueError("execute_ticks 必须位于 [1,24]")
    if args.max_plans_per_episode is not None and args.max_plans_per_episode <= 0:
        raise ValueError("max_plans_per_episode 必须为正整数")
    if min(args.grace_seconds, args.max_control_seconds, args.episode_timeout_s) <= 0:
        raise ValueError("时间预算必须为正数")
    episodes = select_episodes(
        dataset_root,
        args.split,
        tasks=args.task,
        explicit_indices=args.episode_index,
        max_episodes=args.max_episodes,
    )
    episodes = stratified_limit(episodes, args.episodes_per_task)
    output_root.mkdir(parents=True, exist_ok=True)
    missing_data = missing_episode_files(dataset_root, episodes)
    evaluation_contract = {
        "schema_version": 1,
        "created_at_utc": utc_now(),
        "dataset_root": str(dataset_root),
        "split": args.split,
        "selected_episode_indices": [int(row["episode_index"]) for row in episodes],
        "selected_task_counts": dict(Counter(str(row["task"]) for row in episodes)),
        "wam_backend": args.wam_backend,
        "wam_endpoint": f"{args.wam_host}:{args.wam_port}",
        "execute_ticks": args.execute_ticks,
        "max_plans_per_episode": args.max_plans_per_episode,
        "plan_offsets": [1, 4, 8, 12, 16, 24],
        "control_fps": 30.0,
        "grace_seconds": args.grace_seconds,
        "max_control_seconds": args.max_control_seconds,
        "safety_mode": args.safety_mode,
        "controller_mode": args.controller_mode,
        "record_video": args.record_video,
        "data_preflight": {
            "passed": not missing_data,
            "missing_episode_count": len(missing_data),
            "missing_episodes": missing_data,
        },
    }
    atomic_json(output_root / "evaluation_contract.json", evaluation_contract)
    if missing_data and not args.allow_missing_data:
        preview = ", ".join(str(index) for index in list(missing_data)[:10])
        raise FileNotFoundError(
            f"选中的 {len(episodes)} 条 episode 中有 {len(missing_data)} 条缺少 parquet/双路RGB，"
            f"例如: {preview}。完整清单已写入 evaluation_contract.json；"
            "请先同步数据。若只检查元数据，可增加 --allow-missing-data。"
        )
    if args.wam_backend == "websocket" and not args.dry_run:
        if not server_reachable(args.wam_host, args.wam_port):
            raise RuntimeError(
                f"WAM 服务 {args.wam_host}:{args.wam_port} 不可达；"
                "请先运行 start_mobilemanibench_main_server.sh"
            )
    if args.dry_run:
        for row in episodes:
            plans, ticks = max_plans_for_episode(
                int(row["length"]),
                control_fps=30.0,
                execute_ticks=args.execute_ticks,
                grace_seconds=args.grace_seconds,
                max_seconds=args.max_control_seconds,
            )
            plans, ticks = cap_episode_budget(
                plans,
                ticks,
                max_plans=args.max_plans_per_episode,
                execute_ticks=args.execute_ticks,
            )
            print(
                f"episode={row['episode_index']} task={row['task']!r} "
                f"asset={row.get('asset_type')}/{row.get('object_group')} "
                f"max_plans={plans} budget_ticks={ticks}"
            )
        return 0

    state: dict[str, Any] = {
        "status": "running",
        "started_at_utc": utc_now(),
        "updated_at_utc": utc_now(),
        "episodes": {},
    }
    state_path = output_root / "evaluation_state.json"
    if state_path.is_file() and not args.force:
        try:
            state = read_json(state_path)
            state["status"] = "running"
        except Exception:
            pass

    interrupted = False
    try:
        for ordinal, episode in enumerate(episodes, start=1):
            index = int(episode["episode_index"])
            path = report_path(output_root, index)
            existing = load_terminal_report(path)
            existing_outcome = classify_report(existing)
            should_skip = existing is not None and not args.force
            if existing_outcome == "task_failure" and args.rerun_task_failures:
                should_skip = False
            if should_skip:
                print(
                    f"[{ordinal}/{len(episodes)}] episode {index} 已完成: "
                    f"{existing_outcome}，跳过"
                )
                continue

            max_plans, budget_ticks = max_plans_for_episode(
                int(episode["length"]),
                control_fps=30.0,
                execute_ticks=args.execute_ticks,
                grace_seconds=args.grace_seconds,
                max_seconds=args.max_control_seconds,
            )
            max_plans, budget_ticks = cap_episode_budget(
                max_plans,
                budget_ticks,
                max_plans=args.max_plans_per_episode,
                execute_ticks=args.execute_ticks,
            )
            episode_dir = path.parent
            episode_dir.mkdir(parents=True, exist_ok=True)
            log_path = episode_dir / "batch_client.log"
            env = os.environ.copy()
            env.update(
                DATASET_ROOT=str(dataset_root),
                OUTPUT_ROOT=str(output_root),
                WAM_BACKEND=args.wam_backend,
                WAM_HOST=args.wam_host,
                WAM_PORT=str(args.wam_port),
                ISAAC_GPU=str(args.isaac_gpu),
                ISAAC_MIN_FREE_MIB=str(args.isaac_min_free_mib),
                EPISODE_INDEX=str(index),
                MAX_PLANS=str(max_plans),
                EXECUTE_TICKS=str(args.execute_ticks),
                SAFETY_MODE=args.safety_mode,
                CONTROLLER_MODE=args.controller_mode,
                INITIAL_FRAME_INDEX="0",
                INITIAL_STATE_SOURCE="dataset_frame",
                INITIAL_STATE_VALIDATION="strict",
                CONFIG="auto",
                RECORD_VIDEO="1" if args.record_video else "0",
            )
            state["episodes"][str(index)] = {
                "status": "running",
                "attempts": 0,
                "task": episode["task"],
                "max_plans": max_plans,
                "budget_ticks": budget_ticks,
                "started_at_utc": utc_now(),
            }
            atomic_json(state_path, state)
            terminal = None
            last_error = "unknown batch failure"
            last_return_code: int | None = None
            for attempt in range(args.max_retries + 1):
                # 上一次 docker exec 即使已被 timeout 杀掉，容器内 Python 仍可能存活。
                terminate_container_episode_processes(
                    args.container_name, output_root, index
                )
                print(
                    f"[{ordinal}/{len(episodes)}] episode={index} task={episode['task']!r} "
                    f"attempt={attempt + 1} max_plans={max_plans}"
                )
                state["episodes"][str(index)]["attempts"] = attempt + 1
                atomic_json(state_path, state)
                started = time.monotonic()
                try:
                    with log_path.open("a", encoding="utf-8") as log:
                        log.write(
                            f"\n[{utc_now()}] attempt={attempt + 1} "
                            f"max_plans={max_plans}\n"
                        )
                        result = subprocess.run(
                            ["bash", str(client_script)],
                            env=env,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=args.episode_timeout_s,
                            check=False,
                        )
                    last_return_code = int(result.returncode)
                    last_error = f"client exit code {last_return_code}"
                except subprocess.TimeoutExpired:
                    last_return_code = None
                    last_error = (
                        f"client timeout after {args.episode_timeout_s:.1f} seconds"
                    )
                    terminate_container_episode_processes(
                        args.container_name, output_root, index
                    )
                terminal = load_terminal_report(path)
                elapsed = time.monotonic() - started
                if terminal is not None:
                    outcome = classify_report(terminal)
                    if outcome not in {"system_error", "incomplete", "missing"}:
                        break
                if last_return_code not in (None, 0):
                    terminate_container_episode_processes(
                        args.container_name, output_root, index
                    )
                print(f"episode {index} attempt {attempt + 1} 失败: {last_error}")
                state["episodes"][str(index)]["last_attempt_wall_s"] = elapsed
            if terminal is None or classify_report(terminal) == "system_error":
                mark_batch_failure(path, index, last_error, last_return_code)
                terminal = load_terminal_report(path)
            outcome = classify_report(terminal)
            if outcome in {"system_error", "incomplete", "missing"}:
                log_tail = ""
                if log_path.is_file():
                    log_tail = log_path.read_text(
                        encoding="utf-8", errors="replace"
                    )[-8192:]
                fatal_marker = infrastructure_failure(log_tail)
                if fatal_marker is not None:
                    raise RuntimeError(
                        f"基础设施不可用（{fatal_marker}），已停止批量评估；"
                        f"详见 {log_path}"
                    )
            state["episodes"][str(index)].update(
                status=outcome,
                finished_at_utc=utc_now(),
                return_code=last_return_code,
            )
            state["updated_at_utc"] = utc_now()
            atomic_json(state_path, state)
            summarize(
                dataset_root,
                output_root,
                split=args.split,
                explicit_indices=[int(row["episode_index"]) for row in episodes],
            )
    except KeyboardInterrupt:
        interrupted = True
        print("收到中断；已保存断点状态。")
    except Exception as error:
        state["status"] = "failed"
        state["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        if interrupted:
            state["status"] = "interrupted"
        elif state.get("status") != "failed":
            state["status"] = "completed"
        state["updated_at_utc"] = utc_now()
        atomic_json(state_path, state)
        summary = summarize(
            dataset_root,
            output_root,
            split=args.split,
            explicit_indices=[int(row["episode_index"]) for row in episodes],
        )
        overall = summary["overall"]
        print(
            f"[evaluation] success={overall['success']}/{overall['selected']} "
            f"rate={overall['conservative_success_rate']:.4f} "
            f"coverage={overall['coverage']:.4f}"
        )
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
