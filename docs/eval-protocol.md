# 评测协议：精度–成本–内存（Deng 2020 口径）

这份文件说明 `snn_jepa/eval/` 里那套统计到底在算什么、为什么这么算、以及怎么把数字写进论文表。

## 1. 三条口径（论文脚注要照抄）

| 口径 | 我们的实现 | 为什么 |
|---|---|---|
| **按 T 累计** | hooks/注意力记账每次调用都累加，模型跑 T 步就自动累计 T 次 | SNN 的能耗是 Σ_t，只报单步等于作弊 |
| **分列乘加** | 稠密输入层记 1 乘 + 1 加；0/1 脉冲输入层只记加，且按非零占比折算 | 这就是 MAC 与 SOP 的严格区别 |
| **三项内存** | 权重 / 激活峰值 / 膜电位（脉冲另计 1 bit） | 端侧先撞墙的常常是内存，不是算力 |

能耗常数：Horowitz 45nm 32-bit 浮点，乘 **3.7 pJ**、加 **0.9 pJ** → 稠密 MAC = 4.6 pJ，脉冲 SOP = 0.9 pJ。
不计入：LIF 自身的乘加、LayerNorm / softmax / GELU（与 Deng 一致，论文脚注写明）。

## 2. 输出字段怎么读

| 字段 | 含义 | 论文里怎么用 |
|---|---|---|
| `mul_g` / `add_g` | 单样本乘/加次数（已乘 T） | 主表的成本列 |
| `macs_g` | 若全按稠密算的 MAC 数 | 和 ANN 基线对齐 |
| `spike_layer_frac` | 有多少比例的 MAC 真的跑在 0/1 输入上 | **最关键**：这是「脉冲有没有落到算力上」的证据 |
| `spike_density` | 脉冲域内部发放密度 | 严格意义的稀疏率，替代过去含糊的 spike_ratio |
| `add_over_mul` | 加乘比 | >1 说明「省乘法、贵加法」，要正面解释 |
| `energy_mj_45nm` | 理论能耗 | 主表 |
| `energy_ratio_vs_ann` | 与同结构稠密 ANN 的能耗比 | **>1 就要敢报**，藏起来一定被问 |
| `*_mem_kb` | 三项内存 | 端侧部署那一段 |

## 3. 现状基线（toy，0.465M 参数，T=2，u_th=1.0，v2 结构）

```
mul_g 0.0024 | add_g 0.0030 | macs_g 0.0117
spike_layer_frac 0.7967 | spike_density 0.0710 | add_over_mul 1.278
energy 0.0115 mJ | ann_energy 0.0536 mJ | energy_ratio_vs_ann 0.214
mem: weight 113.6 | act 13.5 | mem_pot 108.0 | spike 0.8 KB
linear_probe 0.7344（随机 0.333）
```

**这组数字是怎么来的（v1 → v2 的结构改造，写在论文方法里的一段）**

v1 的顺序是 `LayerNorm → Linear → LIF`，Linear 吃的是稠密浮点，脉冲只发生在残差相加处，
实测 `spike_layer_frac = 0.00`、`energy_ratio_vs_ann = 1.00`——花 SNN 的训练成本，报 ANN 的能耗。
v2 换成 SDT 的顺序 `LayerNorm → LIF → Linear`，线性层直接吃 0/1 输入，乘加退化为按非零占比折算的稀疏累加（SOP）。

改造后 `spike_layer_frac = 0.797`、`spike_density = 0.071`、`energy_ratio = 0.214`，
即**同等结构下能耗降到稠密 ANN 的 21%（约 4.7×）**，而线性探针精度从 0.7422 到 0.7344（噪声内）。

仍然按稠密 MAC 记账、不虚报的三处（论文必须写明）：
1. softmax 注意力的两处 matmul（q@k^T、attn@v）；
2. 注意力输出到 `proj` 之间不做脉冲——`attn@v` 是 softmax 加权平均，幅值比 LayerNorm 后小一个量级，
   此处强行 LIF 会整层不发放、`proj` 退化为死层；
3. patch tokenizer 的第一层投影（输入是事件计数特征，不是脉冲）。

`tests/test_smoke.py` 里 `test_encoder_linears_see_spikes` 与 `test_spike_energy_below_ann`
把这两条护栏钉住了：`qkv / fc1 / fc2` 的输入一旦退回稠密，测试直接红。

## 4. T × u_th 敏感性（Deng Fig. 13 的对应物，v2 实测）

```
T=1  u_th=1.0  acc 0.6875   add 0.0016G  E 0.0059 mJ  ratio 0.219
T=2  u_th=1.0  acc 0.7500   add 0.0030G  E 0.0115 mJ  ratio 0.214   ← 训练时用的预算，前沿拐点
T=4  u_th=1.0  acc 0.6094   add 0.0060G  E 0.0228 mJ  ratio 0.213
T=6  u_th=1.0  acc 0.4531   add 0.0093G  E 0.0343 mJ  ratio 0.214
T=2  u_th=0.3  acc 0.3828   add 0.0050G  E 0.0133 mJ  ratio 0.248   ← 阈值太低，无意义发放多、精度掉
```

三个可复现的结论：
1. 成本随 T 近似线性（add_g 0.0016→0.0093），精度不随之上升——模型只在 T=2 上训练过，T 变了就是分布外；
2. u_th 从 1.0 降到 0.3，发放密度从 0.07 涨到 0.29，**能耗反而更高（0.214→0.248）且精度掉一半**：
   这是一条可直接进论文的反直觉结论——「多发放 ≠ 更强，只是更贵」；
3. 在 T=2、u_th=1.0 处拿到当前最优的精度–成本点，可作为后续真实数据集的默认预算起点。

## 5. 怎么跑

```powershell
# 1) 先有权重
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml --set train.steps_per_epoch=400
# 2) 再扫协议（T × u_th）
.\.venv\Scripts\python.exe -m snn_jepa.eval.protocol --config configs/eval_protocol.yaml
# 3) 单测（口径回归）
.\.venv\Scripts\python.exe tests\test_smoke.py
```

产物：`runs/<exp>/protocol/protocol.csv` 和 `protocol.json`，列顺序即论文表顺序。

## 6. 下一步

1. ~~把 `SpikeBlock` 改成「线性层吃脉冲」的结构（SDT 式）~~ —— 已完成，见第 3 节；
2. 剩余三处稠密记账（注意力 matmul、`proj`、tokenizer 投影）已在第 3 节逐条列明，
   论文里给「脉冲化比例 — 省电比例」曲线，而不是一个笼统倍数；
3. 真实数据集（N-MNIST / CIFAR10-DVS）上重跑本协议，把 T / u_th 的选择依据写进实验设置；
4. ~~加 ANN 同参数基线（同深同宽、去掉 LIF），把 `ann_energy` 从「同结构假设」升级成「实测对照」~~
   —— 已完成（`model.kind=ann`），实测表见 `docs/baseline-ann-vs-snn.md`：
   同参数量下 SNN 能耗 0.0115 mJ 对 ANN 0.0536 mJ（4.7×），但**总内存 236 KB 对 140 KB，SNN 更贵**，
   原因是膜电位要 108 KB。这个反直觉结论必须写进论文。
