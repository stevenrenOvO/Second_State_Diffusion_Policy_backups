<div align="center">

# Second State Diffusion Policy

**在 ManiSkill3 上用 Diffusion Policy 学习机器人抓取与插入，并研究训练数据规模的影响**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.5-EE4C2C?logo=pytorch&logoColor=white)
![ManiSkill3](https://img.shields.io/badge/ManiSkill-3.0-4B8BBE)
![Policy](https://img.shields.io/badge/Policy-Diffusion%20(state)-6A4CE2)

<sub>Course group project · 2026.04–05 · Personal backup repository</sub>

</div>

<table>
<tr>
<td align="center"><img src="assets/pickcube_success.gif" width="300"><br><b>PickCube-v1</b> · 成功率 100%（10 ep）</td>
<td align="center"><img src="assets/peg_mp300_success.gif" width="300"><br><b>PegInsertionSide-v1</b> · 300 条数据 · 成功率 50%（30 ep）</td>
</tr>
</table>

> **English summary.** A course project applying Diffusion Policy (state observations, DDPM training + DDIM sampling, receding-horizon execution) to two ManiSkill3 tasks. PickCube reaches 100% success. On the harder PegInsertionSide task, a controlled data-scale study (50 → 500 motion-planning demos, same model and evaluation protocol) raised success from a 30% baseline to **50% at 300 demos**, while 500 demos did not help further.

---

## 目录

- [项目概览](#项目概览)
- [主要结果](#主要结果)
- [方法](#方法)
- [快速开始](#快速开始)
- [仓库结构](#仓库结构)
- [项目状态与分工](#项目状态与分工)
- [局限](#局限)
- [文档索引](#文档索引)

## 项目概览

本项目在 ManiSkill3 仿真平台上训练 Diffusion Policy，比较两个精度要求不同的操作任务：

| 任务 | 说明 | 难点 |
|---|---|---|
| `PickCube-v1` | 抓起方块并移动到目标位置 | 难度较低，作为 sanity check |
| `PegInsertionSide-v1` | 把轴从侧面插入孔中 | 末端对准精度要求高，是主要攻关对象 |

在得到两个任务的 baseline 之后，用控制变量的方式做数据规模实验：模型结构、训练参数和评估口径都保持不变，只改变训练轨迹数，以回答"Peg 不稳定是否由高质量示范数据不足导致"。

## 主要结果

所有成功率都用 `evaluate_checkpoint.py` 按统一口径评估。

### Baseline

| 任务 | 训练数据 | 评估 | 成功率 | 结论 |
|---|---|---|---:|---|
| PickCube | motionplanning 100 条 | 10 ep, `max_steps=100` | **100%** | 稳定收敛 |
| PegInsertionSide | motionplanning 165 条 | 30 ep, `max_steps=350` | 30% | 跑通、有成功 rollout，未稳定收敛 |

### 数据规模实验（PegInsertionSide）

<p align="center"><img src="assets/task3_data_scale.png" width="680"></p>

评估口径：30 episodes，`max_steps=350`，`action_horizon=10`，`inference_steps=20`。

| 训练轨迹数 | 成功率 | 平均奖励 | 平均步数 | 输出目录 |
|---:|---:|---:|---:|---|
| 50 | 36.67% | 98.25 | 275.87 | `output_peg_task3_mp50_20260422/` |
| 100 | 40.00% | 99.87 | 269.63 | `output_peg_task3_mp100_20260422/` |
| 165（baseline） | 30.00% | 105.17 | 291.53 | `output_peg_state_motionplanning_resume/` |
| **300** | **50.00%** | 76.44 | 245.97 | `output_peg_task3_mp300_20260423_final/` |
| 500（实际 498） | 26.67% | 103.12 | 298.67 | `output_peg_task3_mp500_20260423_final/` |

补充实验 · PickCube（30 ep，`max_steps=100`，`action_horizon=8`）：50 条 **93.33%**，200 条 76.67%。

**结论**

- 300 条时成功率最高，为 50%，比 baseline 高 20 个百分点。
- 数据规模和成功率之间不是单调关系：500 条时反而低于 baseline。
- 每档只跑了一个 seed，30 ep 成功率的标准误约 ±9 个百分点，50 / 100 / 165 条之间的差别基本在噪声范围内。

## 方法

```
示范数据 (HDF5)            训练                              推理 / 评估
motionplanning 成功轨迹 ─▶ 观测归一化 + 动作序列切片 ─▶ 条件去噪网络 ─▶ DDIM 20 步采样
state obs + 8 维动作        DDPM 加噪 (100 步, cosine)    EMA 权重          执行前 action_horizon 步后重新规划
```

| 组件 | 设置 |
|---|---|
| 观测 | `state` 状态向量，`obs_horizon=2` |
| 动作 | 8 维 `pd_joint_delta_pos`，预测 `pred_horizon=16` 步 |
| 扩散 | DDPM 训练 100 步（cosine schedule），DDIM 推理 20 步 |
| 网络 | 以观测和时间步为条件的轻量去噪网络（`train_dp.py` 中的 `ConditionalUnet1D`） |
| 训练技巧 | EMA、断点续训、训练中定期评估并保存 `policy_best.pt` |
| 执行 | receding horizon：每次执行前 `action_horizon` 步（PickCube 8，Peg 10）后重新采样 |

## 快速开始

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements_cloud.txt
```

评估数据规模实验中最好的 Peg 模型：

```bash
python evaluate_checkpoint.py \
  --checkpoint output_peg_task3_mp300_20260423_final/checkpoints/policy_best.pt \
  --env PegInsertionSide-v1 --episodes 30 --max-steps 350 \
  --action-horizon 10 --inference-steps 20
```

训练（以 300 条为例）：

```bash
python train_dp.py \
  --data official_demos/PegInsertionSide-v1/motionplanning_subsets/trajectory.state.pd_joint_delta_pos.physx_cpu.mp300.h5 \
  --env PegInsertionSide-v1 --obs-mode state --epochs 200 --batch-size 256 \
  --lr 2e-5 --weight-decay 1e-6 --ema-decay 0.995 --eval-every 20 --eval-episodes 10 \
  --eval-max-steps 350 --action-horizon 10 --num-timesteps 100 --inference-steps 20 \
  --output-dir output_peg_task3_mp300
```

录制视频：

```bash
python record_policy_video.py \
  --checkpoint output_peg_task3_mp300_20260423_final/checkpoints/policy_best.pt \
  --env PegInsertionSide-v1 --out peg_success.mp4 --attempts 40 --require-success \
  --max-steps 350 --action-horizon 10 --inference-steps 20
```

Windows 下的环境变量设置和 baseline 的完整命令见 [任务2 复现指南](docs/任务2_复现指南.md)。

## 仓库结构

```
.
├── train_dp.py                  # Diffusion Policy 训练（DDPM/DDIM、EMA、续训、训练中评估）
├── evaluate_checkpoint.py       # 单独评估 checkpoint，输出 CSV
├── record_policy_video.py       # 用 OpenCV 录制 rollout 视频
├── collect_demos.py             # 读取 / 转换 ManiSkill 官方 HDF5 示范数据
├── run_tasks.py                 # 早期任务运行辅助脚本
├── official_demos/              # 示范数据（含 motionplanning_subsets/ 规模子集）
├── output_pickcube_state_final/          # PickCube baseline
├── output_peg_state_motionplanning_resume/  # Peg baseline（165 条）
├── output_peg_task3_mp{50,100,300,500}_*/   # 数据规模实验
├── output_pick_task3_mp{50,200}_*/          # PickCube 补充实验
├── output_*/                    # 其他早期 / 对照实验
├── logs/                        # 训练、评估、录制日志
├── assets/                      # README 用的图和 GIF
└── docs/                        # 提案、各任务文档与实验记录
```

每个实验输出目录的结构都相同：`checkpoints/policy_{best,last}.pt`、`metrics.csv`、`training_curves.png`、30 ep 评估 CSV 和 `videos/`。

## 项目状态与分工

本仓库是项目的**个人备份**，收录了任务1–3 的代码、数据、checkpoint、日志和视频。任务4、5 由其他成员完成，材料**未收录**。

| 任务 | 内容 | 状态 | 负责人 | 仓库内材料提交者 |
|---|---|---|---|---|
| 任务1 | ManiSkill3 环境搭建与任务验证 | ✅ 已收录 | 待补充 | sleepyquq |
| 任务2 | Diffusion Policy 实现与 baseline 训练 | ✅ 已收录 | 待补充 | sleepyquq |
| 任务3 | 数据规模实验 | ✅ 已收录 | stevenrenOvO | stevenrenOvO |
| 任务4 | 统一评估与视觉扰动 | 未收录 | 待补充 | — |
| 任务5 | 结果整合、报告与展示 | 未收录 | 待补充 | — |

原提案中的分工见 `docs/提案.pdf` 第八节。

## 局限

- 训练的是 `state` policy，策略输入是状态向量，不是提案中设想的视觉输入策略，因此视觉扰动无法进入策略输入。
- 数据规模实验每档只有一个 seed，结论需要多 seed 重复验证。
- baseline（165 条）在任务3 中重新做过一次 30 ep 评估，成功率同为 30%，平均奖励和步数与任务2 的记录（99.19 / 290.4）略有差异，是随机采样不同造成的。

## 文档索引

| 文档 | 内容 |
|---|---|
| [docs/提案.pdf](docs/提案.pdf) | 项目提案 |
| [docs/任务1_环境配置/](docs/任务1_环境配置/) | ManiSkill3 任务配置与 Diffusion Policy 实现说明 |
| [docs/任务2_复现指南.md](docs/任务2_复现指南.md) | baseline 的完整训练、评估、录制命令与结果对应表 |
| [docs/任务2_训练技术记录.md](docs/任务2_训练技术记录.md) | 训练中遇到的问题、分析与解决方法 |
| [docs/任务3_4_5_分工与交接.md](docs/任务3_4_5_分工与交接.md) | 任务3/4/5 的目标、验收标准与交接说明 |
| [docs/任务3_数据规模实验/](docs/任务3_数据规模实验/) | 数据规模实验完整报告与 PickCube 补充报告 |
