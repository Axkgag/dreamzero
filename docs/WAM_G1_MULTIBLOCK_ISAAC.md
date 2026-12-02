# WAM Multiblock / G1 Isaac Sim 闭环验证

## 在线推理语义

该实现对应 `multiblock-wam` 分支训练/评估中的 `gt_history_cached` 模式：

- 一个 rollout window 包含 4 个 block，anchor offsets 为 `[0, 8, 16, 24]`；
- 每个 block 预测 3 个 waypoint，局部 offsets 为 `[2, 4, 8]`；
- block 0 只输入当前 1 帧 RGB，并重建 KV/cross-attention cache；
- block 1--3 各输入上一 anchor 到当前 anchor 已经真实到达的 9 帧 RGB；
- block 1--3 只更新确定性采样 seed，不清空模型 cache；
- 每个 block 完整执行 8 个 30 Hz 控制 tick，才能到达下一 block anchor；
- 完成第 4 个 block 后，以当前末帧作为下一窗口的 block 0，重新建立 cache。

任何 4-tick 重规划、后续 block 只给单帧、把未来数据集图像作为历史输入，都会偏离训练和离线 evaluator 的输入语义，因此服务端会直接拒绝。

## 文件

- `eval_utils/serve_mobilemanibench_multiblock_wam.py`：checkpoint 加载、1/9 帧协议、cache 生命周期、物理计划解码和双卡 rank-0 RPC。
- `scripts/eval/run_mobilemanibench_g1_isaac_multiblock.sh`：预检、WAM 服务和 Isaac 闭环一键启动。
- `tests/eval/test_mobilemanibench_multiblock_online.py`：纯时序单元测试。
- MobileManiBench 的 `unimanip/rsl_ppo/run_wam_g1_isaac_minival.py`：增加真实 9 帧历史采集和服务端时序回执校验。

## 最小运行命令

权重传输完成后，把 `CHECKPOINT` 改为实际目录：

```bash
ssh yihao@4090
cd /data/yihao/codes/dreamzero

CHECKPOINT=/data/yihao/codes/dreamzero/work_dirs/<run>/checkpoint-<step> \
OUTPUT_ROOT=/data/yihao/codes/MobileManiBench/outputs/wam_g1_multiblock_minival \
EPISODE_INDEX=71243 \
MAX_PLANS=4 \
WAM_GPUS=0,1 \
ISAAC_GPU=2 \
bash scripts/eval/run_mobilemanibench_g1_isaac_multiblock.sh
```

`MAX_PLANS=4` 恰好执行一个完整四块窗口，共 32 个控制 tick。先用 4 检查视频、计划诊断和运动方向；确认后再增大。`EXECUTE_TICKS` 在 cached 模式固定为 8，不应改回 4。

单卡 WAM 可使用：

```bash
WAM_GPUS=0 ISAAC_GPU=2 \
CHECKPOINT=/data/yihao/codes/dreamzero/work_dirs/<run>/checkpoint-<step> \
bash scripts/eval/run_mobilemanibench_g1_isaac_multiblock.sh
```

启动器会根据 `WAM_GPUS` 中的 GPU 数量自动计算模型进程数。单卡和双卡使用同一输入/输出协议；双卡是模型并行，不会同时处理两条独立请求。

## 输出检查

每个计划的 `wam_io_diagnostics` 会保存：

- `active_block_index`、`rollout_root_tick` 和 `block_anchor_offset`；
- `cache_reset`、`cache_reset_reason` 和 `input_history_frames`；
- checkpoint 模型初始化 seed、该 block 的采样 seed；
- Base yaw 单位圆、EEF rotation6D、训练物理范围和动态检查结果。

启动器会从 `wam_preflight.json` 读取 checkpoint 实际使用的
`dynamic_plan_stats/block_plan_*.json`，并把同一路径传给 Isaac 客户端。
`io_contract_report.json` 会分别记录动态 stats 的 `[2,4,8]`、旧
`extensions.json` 的 `[1,4,8,12,16,24]`，并用运行时响应硬校验 offsets 和
block anchors，不能再把旧单帧契约误报为 multiblock 契约。

当前仓库随附的逐 offset 运动阈值文件仍是旧单帧版本，不包含 offset 2。因此
`wam_io_diagnostics.training_dynamics.available=false`，不会伪造动态门禁通过。
`unrestricted` 模式允许继续执行；若使用 `strict`，应先从 multiblock 训练集生成
覆盖 `[2,4,8]` 的逐 offset 动态统计。

视频和报告位于：

```text
${OUTPUT_ROOT}/episode_<episode_index>/
  wam_g1_main_minival.mp4
  minival_report.json
  io_contract_report.json
  plans.json
  control_ticks.json
```

`minival_report.json` 的 `task_success` 才表示任务成功；`status=passed` 只表示闭环执行过程未被软件门禁或运行错误中断。

## 当前验证状态

- Python、Shell 语法检查通过；
- 22 个闭环协议、设备迁移和时序测试通过；
- checkpoint `conf.yaml` 权重预检通过，识别为 4 blocks、stride 8、local offsets `[2,4,8]`、model-init seed 42；
- 真实 transform/collator 的 1 帧和 9 帧 batch 冒烟测试通过；
- 4090 数据集已补齐 A100 上的 `meta/dynamic_plan_stats/*.json`；
- 已使用 `mobilemanibench_g1_5tasks_wan22_5b_v2_clean_prior_physical_consistency/checkpoint-10000`
  在 GPU 1 运行单卡 WAM、GPU 0 运行 Isaac；
- episode 71243 的完整 4-block 最小闭环通过：4 条计划全部接受，缓存输入帧数为
  `[1,9,9,9]`，共执行 32 个控制 tick，并生成 56 帧视频；
- 本次 32-tick 最小验证的 `task_success=false`，表示任务尚未在短时运行内完成，
  不是软件执行失败。
