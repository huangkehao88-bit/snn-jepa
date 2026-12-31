# SNN × 事件视觉 × JEPA —— 研究代码骨架

三篇论文共用的最小可跑骨架：事件数据 → 稀疏 token → 脉冲骨干 → JEPA 预训练 → 评测/能耗。

当前状态：**可直接跑通 toy 流程**（合成事件流，无需下载数据集），真实数据接口留好。

## 目录

```
snn-jepa/
├── configs/                # yaml 配置
├── snn_jepa/
│   ├── data/
│   │   ├── events.py       # 事件切片 / 合成数据 / npy 读取
│   │   └── tokenizer.py    # voxel 与稀疏 patch 两种 tokenizer
│   ├── models/
│   │   ├── lif.py          # LIF 神经元（代理梯度）
│   │   ├── spike_vit.py    # 简化 SDT 骨干（spike-driven attention）
│   │   └── jepa.py         # online/target EMA + predictor + SIGReg
│   ├── train/
│   │   ├── pretrain_jepa.py
│   │   └── linear_probe.py
│   ├── eval/
│   │   └── energy.py       # SOPs / 能耗估算
│   └── utils/              # 配置、种子、日志
├── scripts/                # 一键脚本
└── tests/                  # 冒烟测试
```

## 环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

CPU 也能跑 toy；真实训练要 CUDA 版 torch（Blackwell/RTX 50 系必须 cu128+，
选源与踩坑见 `requirements.txt` 里的注释）。本机现状：torch 2.14.1+cu130，
RTX 5060 Ti 8GB，`torch.cuda.get_device_capability(0) == (12, 0)`。

```powershell
# 强制用 GPU（默认 device=auto，有卡就用卡）
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml --set device=cuda
```

注意：**toy 这种小模型在 GPU 上反而更慢**（实测 26.6s vs CPU 13.5s，kernel 启动开销占满），
指标完全一致（`energy_ratio_vs_ann` 0.2143）。GPU 的收益要到真实数据集上才体现。

## 跑通 toy

```powershell
# 1) 冒烟测试：不落盘，只验证前向/反向/EMA/SOPs
.\.venv\Scripts\python.exe tests\test_smoke.py

# 2) 预训练（合成事件流，CPU 十几秒）
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml --set train.steps_per_epoch=400

# 3) 线性探测
.\.venv\Scripts\python.exe -m snn_jepa.train.linear_probe --config configs/p1_jepa_toy.yaml
```

预期（本机已实测）：
- `smoke ok`（8 项：前向/反向、EMA、字段、T 累计、SOP 分支、膜电位不随 T、脉冲覆盖率护栏）
- 400 步 loss 从 0.76 降到 ~0.17，0.315M 可训练参数
- 线性探测 **0.734**（3 类，随机 0.33）→ 说明管线能学到东西
- 能耗：`spike_layer_frac 0.797`、`energy_ratio_vs_ann 0.214`（≈ 4.7× 省电）

注意：toy 任务只验证"数据→token→脉冲骨干→JEPA→评测→能耗"这条链路是通的，**数字本身没有科学意义**；类数太少或步数太短时会掉到随机水平（曾用 10 类测出 0.13），这不是 bug。

`--set a.b=value` 可临时覆盖任意 yaml 字段，不用改文件。

## 接真实数据

- **DVS128 / CIFAR10-DVS / N-Caltech101**：用 `spikingjelly.datasets` 下载并切片，导出成 `(N, T, 2, H, W)` 的 npy 或逐样本 `.npz`，然后在 `configs` 里把 `data.source` 改成 `npy`、填 `data.root`。
- **Gen1 / 1Mpx**：HDF5，事件字段为 `(x, y, t, p)`，用 `events.py: load_h5_events` 读取后按 `dt` 切片。
- **DSEC**：光流 GT 用 `.h5` 的 `flow_forward`，评测用官方 `flow_transforms`。

> Windows 上 `DataLoader(num_workers>0)` 容易卡死，配置里默认 0；Linux 上再调大。

## 论文路线（v2 已收敛，详见 `docs/paper-roadmap-v2.md`）

| 定位 | 内容 | 代码落点 |
|---|---|---|
| **P1 主攻** | Event-Spike-JEPA：事件原生稀疏 token + 全脉冲 JEPA 预训练，主图「标注比例–精度」 | `data/tokenizer.py`、`models/jepa.py`（时间外推掩码、发放率正则） |
| P2 降级 | 事件–帧按需融合 | 若单独成篇再新增 `models/fusion.py`；否则只作为 P1 的应用章节 |
| P4 保底 | 诊断型：「脉冲 JEPA 到底学到了什么」 | 发放率/频域/掩码策略的消融，复用现有 `eval/` |
| P3 放弃 | 事件脉冲世界模型 | 一个月内四篇抢跑 + 算力付不起 |

## 能耗与算子口径

统一走 `eval/energy.py: measure_ops()`，口径按 Deng et al. 2020（Neural Networks 121:294–307）：

- **按 T 累计**：SNN 成本是 Σ_t，不是单步
- **分列乘加**：稠密层记 MAC，0/1 脉冲输入层只记加法并按非零占比折算（SOP）
- **三项内存**：权重 / 激活峰值 / 膜电位（脉冲另计 1 bit）
- 常数：45nm 32-bit 浮点，乘 3.7 pJ、加 0.9 pJ（稠密 MAC = 4.6 pJ，SOP = 0.9 pJ）

关键字段 `spike_layer_frac`（多少算力真的跑在脉冲上）和 `energy_ratio_vs_ann`（>1 说明比稠密 ANN 还贵）。

**结构前提**：只有 `qkv / fc1 / fc2` 的输入是 0/1 脉冲，SOP 才成立。`SpikeBlock` 用的是
`LayerNorm → LIF → Linear`（SDT 顺序）；`proj`、softmax 注意力的两处 matmul、tokenizer 投影
仍按稠密 MAC 记账，`spike_layer_frac ≈ 0.80` 就是这三处的代价。改结构前先看
`docs/eval-protocol.md` 第 3 节，跑完 `tests/test_smoke.py` 里的两条护栏。

```powershell
.\.venv\Scripts\python.exe -m snn_jepa.eval.protocol --config configs/eval_protocol.yaml
```

细节、字段说明与当前基线读数见 `docs/eval-protocol.md`。

### ANN 对照臂（论文主表必需）

```powershell
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml --set model.kind=ann --set train.out_dir=runs/p1_ann --set train.steps_per_epoch=400
.\.venv\Scripts\python.exe -m snn_jepa.train.linear_probe   --config configs/p1_jepa_toy.yaml --set model.kind=ann --set train.out_dir=runs/p1_ann
```

`models/dense_vit.py` 与 `spike_vit.py` 同深同宽、同注意力写法，只把脉冲换成 GELU，
所以参数量、MAC 数都对齐，可以同表比较。实测结果（含「SNN 内存反而更贵」这个反直觉结论）
写在 `docs/baseline-ann-vs-snn.md`。

## 约定

- 能耗口径统一走 `eval/energy.py`，细节见 `docs/eval-protocol.md`。
- 所有实验用 yaml 驱动，结果落 `runs/<exp>/metrics.json`，方便最后统一画图。
- 不改 `snn_jepa/utils/` 里的日志格式，否则汇总脚本要改。
