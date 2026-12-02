#!/usr/bin/env python3
"""阶段 5：固定 RGB clip 调用 WAM，只做计划检查与 ghost replay。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval_utils.wam_g1_validation.cli import (  # noqa: E402
    load_request_fixture,
    make_wam_client,
    synthetic_request,
)
from eval_utils.wam_g1_validation.contracts import CameraContract  # noqa: E402
from eval_utils.wam_g1_validation.runtime import Stage5OpenLoopValidator  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mock", "npz", "websocket"), default="mock")
    parser.add_argument("--fixture-npz", type=Path, help="固定 RGB/state/anchor 输入 fixture。")
    parser.add_argument("--plan-npz", type=Path, help="NPZ backend 的物理计划。")
    parser.add_argument("--plan-stats", type=Path, help="normalized 服务响应对应的 plan stats。")
    parser.add_argument("--instruction", default="pick up the object and place it at the goal")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--camera-width", type=int, default=520)
    parser.add_argument("--camera-height", type=int, default=520)
    parser.add_argument("--camera-fps", type=float, default=30.0)
    parser.add_argument("--mock-latency-s", type=float, default=0.0)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/wam_g1_validation/stage5")
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    camera = CameraContract(
        width=args.camera_width, height=args.camera_height, control_fps=args.camera_fps
    )
    request = (
        load_request_fixture(args.fixture_npz, camera, args.instruction)
        if args.fixture_npz
        else synthetic_request(camera, args.instruction)
    )
    client = make_wam_client(
        args.backend,
        host=args.host,
        port=args.port,
        stats_path=args.plan_stats,
        plan_npz=args.plan_npz,
        mock_latency_s=args.mock_latency_s,
    )
    report = Stage5OpenLoopValidator(client, args.output_dir).run(request)
    print(f"[stage5] status={report['status']} output={args.output_dir.resolve()}")
    return 0 if report["status"] == "passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
