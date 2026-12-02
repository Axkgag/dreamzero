#!/usr/bin/env python3
"""阶段 7：固定种子集合的随机任务闭环评估与聚合指标。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_utils.wam_g1_validation.cli import make_environment, make_wam_client  # noqa: E402
from eval_utils.wam_g1_validation.clients import AsyncLatestOnlyPlanner  # noqa: E402
from eval_utils.wam_g1_validation.contracts import CameraContract, SafetyConfig  # noqa: E402
from eval_utils.wam_g1_validation.runtime import (  # noqa: E402
    RandomTaskSampler,
    SafeClosedLoopRunner,
    aggregate_stage7,
)


DEFAULT_SEEDS = (1140, 1141, 1142, 1143, 1144, 2027, 2028, 2029, 2030, 2031)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "websocket"), default="mock")
    parser.add_argument("--env-factory", default="mock")
    parser.add_argument("--env-factory-kwargs", default="{}")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--plan-stats", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-ticks", type=int, default=300)
    parser.add_argument("--replan-interval-ticks", type=int, default=4)
    parser.add_argument("--execute-ticks", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--mock-latency-s", type=float, default=0.0)
    parser.add_argument(
        "--realtime-pacing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/wam_g1_validation/stage7"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds 不允许重复")
    safety = SafetyConfig(execute_ticks=args.execute_ticks)
    camera = CameraContract(control_fps=safety.control_fps)
    env = make_environment(
        args.env_factory,
        camera=camera,
        safety=safety,
        factory_kwargs=json.loads(args.env_factory_kwargs),
    )
    client = make_wam_client(
        args.backend,
        host=args.host,
        port=args.port,
        stats_path=args.plan_stats,
        plan_npz=None,
        mock_latency_s=args.mock_latency_s,
    )
    planner = AsyncLatestOnlyPlanner(client)
    sampler = RandomTaskSampler()
    summaries = []
    try:
        runner = SafeClosedLoopRunner(
            env,
            planner,
            safety,
            args.output_dir / "episodes",
            camera,
            replan_interval_ticks=args.replan_interval_ticks,
            realtime_pacing=args.realtime_pacing,
        )
        for episode_id, seed in enumerate(args.seeds):
            task = sampler.sample(seed)
            summaries.append(runner.run_episode(episode_id, task, args.max_ticks))
        report = aggregate_stage7(summaries, args.output_dir)
        print(
            f"[stage7] episodes={report['episode_count']} "
            f"success_rate={report['success_rate']} output={args.output_dir.resolve()}"
        )
        return 0
    finally:
        planner.close()
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
