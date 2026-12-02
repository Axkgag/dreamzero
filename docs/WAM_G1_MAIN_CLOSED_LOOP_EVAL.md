# Main WAM / G1 Isaac Sim 验证集闭环评估

本实现面向 `wam-main-isaac-minival` 分支和 main 单窗口 checkpoint：

```text
RGB/state(t) -> WAM [1,4,8,12,16,24] -> 执行4 tick -> RGB/state(t+4)
```

验证集由 `meta/plan_splits.json` 唯一确定，共 286 条 episode。初始化允许使用
数据集 frame 0 状态；闭环开始后不读取未来 RGB 或 GT 动作。PartNet 与 UniDoor
均由同一个 runner 恢复，open/close 环境配置根据 episode 自动选择。

批量运行前会检查每条 episode 的 parquet、head RGB 和 wrist RGB 是否齐全。若数据
尚未完整同步，程序会在启动 Isaac 前退出，并将缺失清单写入
`evaluation_contract.json`；`--allow-missing-data` 只应用于元数据检查，不应用于正式评估。

UniDoor/window 资产的 Collada 网格需要 `internutopia` 环境包含 `pycollada`。当前
`lyh-wam` 已安装；重建容器环境时可执行：

```bash
docker exec lyh-wam /root/miniconda3/bin/conda run -n internutopia \
  python -m pip install pycollada
```

## 1. 常驻启动 WAM

```bash
cd /data/yihao/codes/dreamzero-main-isaac

CHECKPOINT=/data/yihao/codes/dreamzero-main-isaac/work_dirs/mobilemanibench_g1_5tasks_wan22_5b_baseline/checkpoint-10000 \
WAM_GPUS=0,1 \
WAM_PORT=8000 \
bash scripts/eval/start_mobilemanibench_main_server.sh
```

`WAM_NPROC` 自动等于 `WAM_GPUS` 中的 GPU 数量，不需要单独设置。模型初始化 seed
读取 checkpoint，Flow sampler 使用 `WAM_SAMPLER_SEED`，默认 1140。

## 2. 五任务小规模预检

另开终端：

```bash
cd /data/yihao/codes/dreamzero-main-isaac

python scripts/eval/evaluate_mobilemanibench_g1_isaac_val.py \
  --dataset-root /data/yihao/codes/MobileManiBench/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1 \
  --output-root /data/yihao/codes/MobileManiBench/outputs/main_checkpoint10000_val_smoke \
  --split val \
  --episodes-per-task 1 \
  --max-plans-per-episode 1 \
  --wam-port 8000 \
  --isaac-gpu 2 \
  --record-video
```

`--max-plans-per-episode` 只用于快速检查场景和协议；它得到的任务成功率没有评估意义。

先用 `--wam-backend gt` 运行同一组 episode，可以验证场景恢复、成功判定和控制栈，
且不要求启动 WAM 服务。

正式启动前可增加 `--dry-run` 只检查 split、任务预算和数据完整性。完整验证应显示
286 条数据全部通过；缺一条也不会进入 Isaac。

## 3. 完整验证集

```bash
python scripts/eval/evaluate_mobilemanibench_g1_isaac_val.py \
  --dataset-root /data/yihao/codes/MobileManiBench/datasets/MobileManipVLA_dreamzero_g1_5tasks/g1 \
  --output-root /data/yihao/codes/MobileManiBench/outputs/main_checkpoint10000_val_closed_loop \
  --split val \
  --wam-port 8000 \
  --isaac-gpu 2
```

默认不编码视频，以减少 286 条评估的存储与编码开销；需要全部视频时增加
`--record-video`。每条 episode 的控制预算为：

```text
min(原轨迹长度 + 2秒, 12秒)
```

成功会提前停止。程序支持中断续跑：已有终态报告会被跳过，WAM 服务不需要重新加载。

## 4. 输出

```text
OUTPUT_ROOT/
  evaluation_contract.json
  evaluation_state.json
  summary.json
  failure_cases.json
  episode_XXXXXX/
    minival_report.json
    plans.json
    control_ticks.json
    io_contract_report.json
    initial_state_restore_report.json
    batch_client.log
```

`summary.json` 同时报告总体/分任务成功率、覆盖率、系统错误、安全拒绝、推理延迟和
bootstrap 95% 置信区间。保守成功率的分母始终是选中的全部验证 episode，系统错误
不会被静默移出分母。
