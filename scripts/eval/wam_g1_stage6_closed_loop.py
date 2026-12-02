#!/usr/bin/env python3
"""阶段 6：异步 WAM + 近期 1--4 tick + 完整安全约束的低风险闭环。"""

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
from eval_utils.wam_g1_validation.contracts import (  # noqa: E402
    CameraContract,
    SafetyConfig,
)
from eval_utils.wam_g1_validation.runtime import (  # noqa: E402
    RandomTaskSampler,
    SafeClosedLoopRunner,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "websocket"), default="mock")
    parser.add_argument(
        "--env-factory",
        default="mock",
        help="mock 或实现 G1Environment 的 python.module:function。",
    )
    parser.add_argument("--env-factory-kwargs", default="{}", help="环境工厂 JSON 参数。")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--plan-stats", type=Path)
    parser.add_argument("--seed", type=int, default=1140)
    parser.add_argument("--episode-id", type=int, default=0)
    parser.add_argument("--max-ticks", type=int, default=120)
    parser.add_argument("--replan-interval-ticks", type=int, default=4)
    parser.add_argument("--execute-ticks", type=int, choices=(1, 2, 3, 4), default=2)
    parser.add_argument("--max-base-linear-mps", type=float, default=0.08)
    parser.add_argument("--max-base-yaw-rps", type=float, default=0.20)
    parser.add_argument("--max-eef-linear-mps", type=float, default=0.05)
    parser.add_argument("--max-eef-angular-rps", type=float, default=0.20)
    parser.add_argument("--plan-timeout-s", type=float, default=0.35)
    parser.add_argument("--mock-latency-s", type=float, default=0.0)
    parser.add_argument(
        "--realtime-pacing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="按 30 Hz wall clock 推进，使 WAM wall latency 与 sim tick 对齐。",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/wam_g1_validation/stage6"))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    safety = SafetyConfig(
        execute_ticks=args.execute_ticks,
        max_base_linear_mps=args.max_base_linear_mps,
        max_base_yaw_rps=args.max_base_yaw_rps,
        max_eef_linear_mps=args.max_eef_linear_mps,
        max_eef_angular_rps=args.max_eef_angular_rps,
        plan_timeout_s=args.plan_timeout_s,
    )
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
    task = RandomTaskSampler().sample(args.seed)
    try:
        runner = SafeClosedLoopRunner(
            env,
            planner,
            safety,
            args.output_dir,
            camera,
            replan_interval_ticks=args.replan_interval_ticks,
            realtime_pacing=args.realtime_pacing,
        )
        summary = runner.run_episode(args.episode_id, task, args.max_ticks)
        print(
            f"[stage6] success={summary['success']} reason={summary['termination_reason']} "
            f"output={args.output_dir.resolve()}"
        )
        # 任务失败不是程序错误；报告必须保留并交由阶段 7 统计。
        return 0
    finally:
        planner.close()
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
