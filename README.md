# SNN × 事件视觉 × JEPA

[![ci](https://github.com/huangkehao88-bit/snn-jepa/actions/workflows/ci.yml/badge.svg)](https://github.com/huangkehao88-bit/snn-jepa/actions/workflows/ci.yml)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

低功耗视觉表示学习 + 端侧部署方向的研究骨架：**事件数据 → 稀疏 token → 脉冲骨干 → JEPA 自监督 → 精度/能耗/内存评测**。

卖点不是「跑了个 SNN」，而是**算力真的落在脉冲上，并且能给出延迟、能耗、内存三个数字**——
`spike_layer_frac`（多少算力跑在 0/1 脉冲上）和 `energy_ratio_vs_ann`（相对同参数量稠密 ANN 的能耗比）
是这个仓库的两个核心指标，任何结构改动都必须让 `tests/test_smoke.py` 里的两条护栏继续绿。

当前状态：**合成数据与磁盘数据（npy/npz）两条链路都跑通**，真实数据集接口（DVS128 / CIFAR10-DVS /
N-MNIST / Gen1）已实现并有测试覆盖，10 条测试全绿，GitHub Actions 每次 push 自动跑。

## 目录

```
snn-jepa/
├── configs/                     # yaml 配置：toy（合成）/ npy（磁盘）/ 评测协议
├── snn_jepa/
│   ├── data/
│   │   ├── events.py            # 合成事件流 + NpyEventDataset（三种磁盘排布）+ build_dataset
│   │   └── tokenizer.py         # 稀疏 patch tokenizer（主张）/ voxel tokenizer（基线）
│   ├── models/
│   │   ├── lif.py               # LIF 神经元 + 代理梯度
│   │   ├── spike_vit.py         # SDT 顺序的脉冲骨干（LayerNorm → LIF → Linear）
│   │   ├── dense_vit.py         # 同深同宽的稠密 ANN 对照臂
│   │   └── jepa.py              # online/target EMA + predictor + SIGReg + build_encoder
│   ├── train/                   # pretrain_jepa.py / linear_probe.py
│   ├── eval/                    # energy.py（SOPs/能耗）、ops.py（算子计数）、protocol.py（T×u_th 扫描）
│   └── utils/                   # 配置、种子、日志
├── scripts/                     # make_demo_dataset.py / collect_results.py / run_*.ps1
├── docs/                        # 评测口径、ANN 对照、论文路线、汇报讲稿
├── tests/test_smoke.py          # 10 条冒烟测试（形状/梯度/口径/护栏/npy 通路）
└── .github/workflows/ci.yml     # Linux CPU CI：测试 + toy + npy + ANN 四段
```

## 环境

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt   # torch 必须按里面的注释单独装，别用 PyPI 默认源
```

- **CPU**：跑通 toy / demo 数据足够了，而且比 GPU 快（小模型 kernel 启动开销占满，见下）。
- **GPU**：Blackwell / RTX 50 系必须 cu128+。本机实测 `torch 2.14.1+cu130`，
  `torch.cuda.get_device_capability(0) == (12, 0)`。选源踩坑写在 `requirements.txt` 注释里。
- **Linux**（云主机 / WSL / 虚拟机）：`pip install torch --index-url https://download.pytorch.org/whl/cpu`
  就能跑 CI 那套；`DataLoader(num_workers)` 在 Linux 可以调大，Windows 保持 0。

## 三步验证（不用下任何数据集）

```powershell
# 1) 冒烟测试：形状 / 反向 / EMA / SOPs 口径 / 结构护栏 / npy 通路
.\.venv\Scripts\python.exe tests\test_smoke.py          # 期望输出 smoke ok

# 2) 生成一份磁盘版事件数据集（逐样本 npz + 大 npy 两种排布），跑通 data.source=npy
.\.venv\Scripts\python.exe scripts\make_demo_dataset.py --out data\demo_events
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs\p1_jepa_npy.yaml --set device=cpu
.\.venv\Scripts\python.exe -m snn_jepa.train.linear_probe --config configs\p1_jepa_npy.yaml --set device=cpu

# 3) 合成数据 toy 全流程（400 步）
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs\p1_jepa_toy.yaml --set train.steps_per_epoch=400
.\.venv\Scripts\python.exe -m snn_jepa.train.linear_probe   --config configs\p1_jepa_toy.yaml

# 汇总所有实验成一张表（markdown / csv，直接进论文）
.\.venv\Scripts\python.exe scripts\collect_results.py --out docs\results.md --csv runs\results.csv
```

`--set a.b=value` 可临时覆盖任意 yaml 字段，不用改文件；`--set steps="[1,2,8]"` 这种列表也支持。

## 实测读数

`scripts/collect_results.py` 的输出（本机，CPU 14 线程 / RTX 5060 Ti 8GB）：

| 实验 | 编码器 | 步数 | 参数(M) | 脉冲覆盖率 | 脉冲密度 | 能耗(mJ) | ANN能耗(mJ) | 能耗比 | 总内存(KB) | 线性探测 | 耗时(s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p1_toy | snn | 400 | 0.4654 | 0.7967 | 0.0706 | 0.0115 | 0.05364 | **0.2143** | 236.0 | 0.7344 | 13.5 |
| p1_toy_gpu | snn | 400 | 0.4654 | 0.7967 | 0.0703 | 0.01149 | 0.05364 | 0.2143 | 236.0 | 0.75 | 25.7 |
| p1_ann | ann | 400 | 0.4639 | 0 | 0 | 0.05364 | 0.05364 | 1 | 140.2 | 0.6641 | 11.1 |
| p1_npy_demo | snn | 400 | 0.4681 | 0.7471 | 0.0631 | 0.0267 | 0.1017 | **0.2621** | 331.8 | 0.5312 | 21.0 |

怎么读这张表（照实说，三条都是论文要承认的）：

1. **能耗比 0.21 ≈ 4.7× 省电**，前提是三层线性（qkv / fc1 / fc2）的输入真的是 0/1 脉冲。
   v1 的结构是 `LayerNorm → Linear → LIF`，脉冲只发生在残差相加处，那时这栏是 **1.00**——等于花 SNN 的成本报 ANN 的能耗。
2. **SNN 内存反而比 ANN 贵**（236 KB vs 140 KB），因为膜电位是驻留状态，占了 46%。
   「脉冲省电」不等于「脉冲省内存」，端侧部署要看是哪一类瓶颈。
3. **toy / demo 上的精度差没有科学意义**。ANN 臂的 JEPA 预测损失能塌到 0.0026，SNN 是 0.11；
   小任务上 `0.7344 > 0.6641` 不能写成「SNN 更强」。真要结论必须上 CIFAR10-DVS / DVS128。

另外两个已实测的工程结论：

- **小模型上 GPU 更慢**：同一份 400 步 toy 训练，CPU 13.5 s、GPU 25.7 s（kernel 启动开销占满）。
  指标完全一致，所以调流程用 CPU，GPU 留给真实数据集。
  注：本机开着 VMware 虚拟机时计时抖动很大（同一命令量到过 20 s 以内也量到过 60 s+），别拿它当 benchmark。
- **`u_th` 降下来不等于更省电**：协议表里 `u_th` 1.0 → 0.3 时脉冲密度 0.07 → 0.29、能耗反而 0.214 → 0.248、精度减半，
  拐点在 `T=2 / u_th=1.0`。这就是「精度 vs 计算量」前沿，比报单点更有说服力。

## 接真实数据

`data.source: npy` 已实现（`NpyEventDataset`），三种排布任选，`configs/p1_jepa_npy.yaml` 是模板：

```
# 排布 A：逐样本一文件，split 用子目录
data/my_dataset/train/sample_0000_3.npz     # 内容 (T,2,H,W) 帧栈 或 (M,4) 原始事件
data/my_dataset/test/sample_0000_3.npz      # 文件名末尾 `_<label>`

# 排布 B：所有文件平铺 + 标签旁文件
data/my_dataset/*.npz + labels.npy          # 与文件字典序同序

# 排布 C：大文件（推荐给 N-MNIST / CIFAR10-DVS 这种规整数据）
data/my_dataset/train.npy  (N,M,4) 或 (N,T,2,H,W)   + train_labels.npy
data/my_dataset/test.npy                            + test_labels.npy
```

- 帧栈 `(T,2,H,W)`（spikingjelly 的 `integral` 表示）→ 按「像素是否被触发」重建事件，时间戳取箱中心；
  原始事件 `(M,4)` → 只做 `t` 归一化与坐标裁剪。变长流补到定长时，**填充行的 `t` 置 −1**，读取时会被丢掉。
- 坐标必须是**像素单位**（0..W−1），不是归一化坐标；`t` 归一化到 [0,1]，`p` 为 ±1。
- 单样本事件太多会吃显存，用 `data.max_events` 截断（随机下采样，按样本种子可复现）。
- `data.source: synthetic | npy` 之外的值会直接报错，不会静默跑错数据。

从 spikingjelly 导出（**这段未在本机验证过，需要先 `pip install spikingjelly`**，仅供照着改）：

```python
import numpy as np
from spikingjelly.datasets.cifar10_dvs import CIFAR10DVS
from spikingjelly.datasets import integrate_events_by_fixed_frames_number

root = r"D:\datasets\CIFAR10DVS"
train_set = CIFAR10DVS(root, data_type="event", split="train", first_splits=True)
frames = []   # 逐样本转成 (T,2,H,W)
for ev, label in train_set:                      # ev: (N,4) = [t,x,y,p]
    f = integrate_events_by_fixed_frames_number(ev, split_by="time",
                                                frames_num=8, H=128, W=128)
    frames.append((f.astype(np.float32), label))
np.save(r"D:\datasets\cifar10dvs_frames\train.npy",
        np.stack([f for f, _ in frames]))
np.save(r"D:\datasets\cifar10dvs_frames\train_labels.npy",
        np.array([l for _, l in frames]))
```

其他数据源：Gen1 / 1Mpx 走 `events.py: load_h5_events`（HDF5，字段 `x,y,t,p`，按 `dt` 微秒切片）；
DSEC 光流 GT 用 `flow_forward`，评测用官方 `flow_transforms`。

## 能耗与算子口径

统一走 `eval/energy.py: measure_ops()`，口径按 Deng et al. 2020（Neural Networks 121:294–307）：

- **按 T 累计**：SNN 成本是 Σ_t，不是单步
- **分列乘加**：稠密层记 MAC；0/1 脉冲输入的层只记加法并按非零占比折算（SOP）
- **三项内存**：权重 / 激活峰值 / 膜电位（脉冲另计 1 bit）
- 常数：45 nm 32-bit 浮点，乘 3.7 pJ、加 0.9 pJ（稠密 MAC 4.6 pJ，SOP 0.9 pJ）

**结构前提**：只有 `qkv / fc1 / fc2` 的输入是 0/1 脉冲，SOP 才成立。`SpikeBlock` 用
`LayerNorm → LIF → Linear`（SDT 顺序）；`proj`、softmax 注意力的两处 matmul、tokenizer 投影仍按稠密 MAC 记账，
`spike_layer_frac ≈ 0.80` 就是这三处的代价。改结构前先看 `docs/eval-protocol.md` 第 3 节，
再跑 `tests/test_smoke.py` 里的 `test_encoder_linears_see_spikes`（有层退回稠密就红）。

```powershell
.\.venv\Scripts\python.exe -m snn_jepa.eval.protocol --config configs\eval_protocol.yaml
```

细节、字段说明与基线读数见 `docs/eval-protocol.md`；ANN 对照见 `docs/baseline-ann-vs-snn.md`。

### ANN 对照臂（论文主表必需）

```powershell
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs\p1_jepa_toy.yaml --set model.kind=ann --set train.out_dir=runs/p1_ann --set train.steps_per_epoch=400
.\.venv\Scripts\python.exe -m snn_jepa.train.linear_probe   --config configs\p1_jepa_toy.yaml --set model.kind=ann --set train.out_dir=runs/p1_ann
```

`models/dense_vit.py` 与 `spike_vit.py` 同深同宽、同注意力写法，只把脉冲换成 GELU，参数量与 MAC 数对齐。

## 论文路线（v2，详见 `docs/paper-roadmap-v2.md`）

| 定位 | 内容 | 代码落点 |
|---|---|---|
| **P1 主攻** | Event-Spike-JEPA：事件原生稀疏 token + 全脉冲 JEPA 预训练，主图「标注比例–精度」 | `data/tokenizer.py`、`models/jepa.py`（时间外推掩码、发放率正则） |
| P2 降级 | 事件–帧按需融合 | 若单独成篇再新增 `models/fusion.py`；否则只作 P1 应用章节 |
| P4 保底 | 诊断型：「脉冲 JEPA 到底学到了什么」 | 发放率/频域/掩码策略消融，复用 `eval/` |
| P3 放弃 | 事件脉冲世界模型 | 一个月内四篇抢跑 + 算力付不起 |

## 下一步（未做）

1. CIFAR10-DVS / N-MNIST 接进来，拿到第一个**真实数据集上的**准确率与脉冲率；
2. 同精度的 ANN 第三臂（当前 ANN 臂是「同参数量」而非「同精度」，论文审稿会问）；
3. 膜电位 int8 量化后的内存账（现在按 fp32 记，端侧实际会更省）；
4. ONNX 导出 → RKNN/TensorRT 量化，测端侧延迟与实际功耗（这一步才开始算「部署」）。

## 约定

- 能耗口径统一走 `eval/energy.py`，细节见 `docs/eval-protocol.md`；不要私自改常数。
- 所有实验用 yaml 驱动，结果落 `runs/<exp>/summary.json`，靠 `scripts/collect_results.py` 汇总。
- 不改 `snn_jepa/utils/` 里的日志格式，否则 `collect_results.py` 要跟着改。
- 提交前跑 `python tests/test_smoke.py`；CI 跑的是同一套。

## 许可

MIT，见 [LICENSE](LICENSE)。
