# WAM / G1 阶段 5--7 测试代码

本目录中的代码把 DreamZero WAM 推理和 Isaac Sim 控制进程解耦。本轮在权重、DreamZero 运行环境和正式 G1 环境尚未传输完成时，只验证代码结构、数据契约、异步时序、安全边界、日志和统计逻辑；不能据此宣称真实 WAM 或真实闭环已通过。

## 文件

```text
eval_utils/wam_g1_validation/
  contracts.py   # RGB、状态、物理计划、控制命令和随机任务契约
  geometry.py    # rotation6D rows、SO(3)、同 anchor 世界系变换
  clients.py     # websocket/NPZ/Mock WAM 与 latest-only 异步规划
  runtime.py     # 阶段 5、阶段 6、阶段 7 主逻辑
  cli.py         # fixture、客户端和 G1 环境工厂

scripts/eval/wam_g1_stage5_open_loop.py
scripts/eval/wam_g1_stage6_closed_loop.py
scripts/eval/wam_g1_stage7_random_eval.py
eval_utils/serve_mobilemanibench_wam.py
tests/eval/test_wam_g1_validation.py
```

## 强制契约

WAM 请求使用 `wam_g1_plan_v1`：

```text
request_id / episode_id / anchor_tick / anchor_sim_time
observation/head_rgb       [T,176,320,3] uint8 RGB
observation/wrist_rgb      [T,176,320,3] uint8 RGB
observation/state          [D]
anchor/base_pose           [x,y,yaw]
anchor/eef_position        [x,y,z]
anchor/eef_rotation        [3,3]
prompt
camera_fps                 30
camera_grid                head_top_left,wrist_top_right,black_bottom
```

WAM 响应必须原样返回 request metadata，并提供：

```text
base_plan_pred             [1,K,4] 或 [K,4]
manipulator_plan_pred      [1,K,>=10] 或 [K,>=10]
target_tick_offsets        [K]，严格递增正整数
output_space               normalized 或 physical
inference_latency_s
block_anchor_offsets       可选；multiblock 计划的 block anchor
```

如果响应为 `normalized`，客户端必须配置与 checkpoint 严格对应的 `--plan-stats`，并调用仓库现有 `MobilePlanTransform.unapply()`。控制层只接受 `output_space=physical`，因此未逆归一化输出不可能被误下发。

远程 multiblock 分支可使用不同的 `target_tick_offsets` 和 `block_anchor_offsets`；代码不硬编码“6 个 waypoint”。闭环每次只执行服务端返回的当前 active block 的近期 1--4 tick，后续 block 通过重新规划/缓存服务继续产生。

## 阶段 5

静态 dry-run：

```bash
python scripts/eval/wam_g1_stage5_open_loop.py \
  --backend mock \
  --output-dir /tmp/wam_g1_stage5_static
```

固定输入 fixture 是 NPZ，至少包含：

```text
head_rgb, wrist_rgb, state_condition
anchor_base_pose, anchor_eef_position, anchor_eef_rotation
```

权重服务到位后：

先在 DreamZero 权重环境启动专用计划服务（不能使用返回 DROID 8D joint action 的旧服务）：

```bash
python eval_utils/serve_mobilemanibench_wam.py \
  --checkpoint /path/checkpoint \
  --plan-stats /path/matching_plan_stats.json \
  --state-stats /path/dataset/meta/stats.json \
  --num-inference-steps 16 --port 8000
```

该服务复用 checkpoint 自带 model config、远程分支的 multiblock transform/collator、`model.get_action()` 和 `MobilePlanTransform.unapply()`。它只返回当前 active block；后续 block 由闭环重规划产生。

然后运行固定 clip：

```bash
python scripts/eval/wam_g1_stage5_open_loop.py \
  --backend websocket --host 127.0.0.1 --port 8000 \
  --fixture-npz /path/fixed_rgb_request.npz \
  --plan-stats /path/matching_plan_stats.json \
  --instruction "..." \
  --output-dir runs/wam_g1_validation/stage5_real
```

输出包含原始物理计划、世界系 ghost 轨迹、网格/FPS/state/instruction 契约和几何统计。阶段 5 不创建环境，也不调用 `env.step()`。

## 阶段 6

无 Isaac/WAM 的时序与安全 dry-run：

```bash
python scripts/eval/wam_g1_stage6_closed_loop.py \
  --backend mock --env-factory mock \
  --execute-ticks 2 --max-ticks 120 \
  --no-realtime-pacing \
  --output-dir /tmp/wam_g1_stage6_static
```

真实运行时 DreamZero 进程只连接 WAM websocket；Isaac 适配器由 `--env-factory python.module:function` 注入，避免在 DreamZero 环境导入 Isaac Lab。工厂接收 `camera`、`safety` 和可选 JSON kwargs，返回对象必须实现：

```python
reset(task) -> RobotState
get_rgb() -> (head_clip, wrist_clip)
state_condition() -> ndarray
step(ControlCommand) -> (RobotState, info)
close()
```

`step()` 的环境侧职责是把受限 Base/EEF/hand 目标转换为 G1 执行器目标，执行 differential IK，并再次对关节目标应用命令携带的 `joint_lower/joint_upper`。禁止用 root teleport 实现 Base 控制。

阶段 6 的固定行为：

- WAM 推理位于单 worker 后台线程，控制循环不等待推理；
- 正式运行默认按 30 Hz wall clock pacing，使实测推理时延正确映射到 sim tick；
- busy 时未开始的请求采用 latest-only 容量 1；
- 使用 `episode_id/request_id/anchor_tick` 拒绝旧 episode、乱序和未知响应；
- 同一条计划始终使用提交时不可变 anchor；
- 到达计划先删除已经过期的 waypoint；
- 每次只 commit 1--4 tick；
- 无计划、commit 用尽或 plan timeout 时发送零 Base 速度并保持 EEF/hand；
- workspace 在当前 Base 坐标系中限制（不是跨场景固定 world box）；Base/EEF 速度、环境上报的 hand/joint bounds 均在下发前限制；
- 每个失败/超时 episode 都保留 `ticks.jsonl` 和 `summary.json`，没有删除路径。

## 阶段 7

静态随机评估：

```bash
python scripts/eval/wam_g1_stage7_random_eval.py \
  --backend mock --env-factory mock \
  --seeds 1140 1141 1142 \
  --max-ticks 60 \
  --no-realtime-pacing \
  --output-dir /tmp/wam_g1_stage7_static
```

正式评估必须冻结 `--seeds`、任务生成器版本、成功判定器和最大 tick。随机项包括 scene、object、物体 pose、初始 Base pose 和 goal pose。成功只读取环境 `info["task_success"]`，测试框架不使用距离阈值自行伪造任务成功。

聚合报告包含成功率、Base/EEF 路径长度、推理延迟、timeout 次数和逐 episode 结果。轨迹跟踪 RMS、碰撞、IK failure 等环境指标应由正式 Isaac 适配器写入每 tick `info`；接入适配器后可以在聚合器中增加对应字段。

## 当前不能执行的项目

以下项目必须等文件传输完成后实测：

1. checkpoint 与 plan statistics 是否严格对应；
2. 真实 WAM 服务是否实现 `wam_g1_plan_v1` 响应；
3. checkpoint 的单块/multiblock offsets；
4. 真实模型输入历史帧数、缓存和推理延迟；
5. MobileManiBench 侧 G1 环境工厂与成功判定；
6. Isaac 中 collision、IK 和 joint clamp 的真实触发行为；
7. 最终任务成功率和 P50/P95 时延。
