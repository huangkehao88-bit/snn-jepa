# ANN vs SNN 实测对照（toy，2026-12-31）

同一份合成事件流、同一套 tokenizer、同一 JEPA 目标、同样 400 步预训练、同一个线性探针
（320 训练 / 128 测试，3 类，随机 0.333）。唯一差别是编码器的块：
`models/dense_vit.py`（LayerNorm→Linear→GELU）对 `models/spike_vit.py`（LayerNorm→LIF→Linear）。

复现命令：

```powershell
# SNN 臂
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml --set train.steps_per_epoch=400
.\.venv\Scripts\python.exe -m snn_jepa.train.linear_probe   --config configs/p1_jepa_toy.yaml

# ANN 臂（同配置，只换 model.kind）
.\.venv\Scripts\python.exe -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml --set model.kind=ann --set train.out_dir=runs/p1_ann --set train.steps_per_epoch=400
.\.venv\Scripts\python.exe -m snn_jepa.train.linear_probe   --config configs/p1_jepa_toy.yaml --set model.kind=ann --set train.out_dir=runs/p1_ann
```

## 主表

| 指标 | SNN（v2，SDT 顺序） | ANN（同深同宽） | 说明 |
|---|---|---|---|
| 参数量 | 0.4654 M | 0.4639 M | 差 0.3%（LIF 无参数），可直接同表比 |
| 线性探针精度 | **0.7344** | 0.6641 | 见下方「为什么不能直接下结论」 |
| 稠密 MAC（若全稠密） | 0.0117 G | 0.0117 G | 完全一致，证明结构对齐 |
| 乘法 | 0.0024 G | 0.0117 G | SNN 只剩注意力 + proj + tokenizer |
| 加法（含 SOP 折算） | 0.0030 G | 0.0117 G | 按非零占比折算 |
| 理论能耗 | **0.0115 mJ** | 0.0536 mJ | 45nm，3.7 / 0.9 pJ |
| 能耗比 | 0.214 | 1.000 | SNN ≈ ANN 的 1/4.7 |
| 权重内存 | 113.6 KB | 113.2 KB | 基本持平 |
| 激活峰值内存 | 13.5 KB | 27.0 KB | 脉冲 1 bit，激活更省 |
| 膜电位内存 | 108.0 KB | 0 | **SNN 的额外代价** |
| 脉冲内存 | 0.8 KB | 0 | — |
| 总内存 | 236.0 KB | 140.2 KB | **SNN 反而多 68%** |

## 三条必须照实写的结论

1. **算力上 SNN 确实便宜 4.7 倍**，代价是精度这条 toy 上没法比较（下条）。
   能耗优势的来源可拆：脉冲层只算稀疏加法（`spike_layer_frac 0.797`、`spike_density 0.071`），
   而注意力两处 matmul、`proj`、tokenizer 投影仍是稠密 MAC。

2. **内存上 SNN 是亏的**：膜电位要为每个 LIF 层驻留一份 fp32 状态（toy 里 108 KB，占总量 46%），
   ANN 没有这项。端侧部署时这会直接吃掉 SRAM 预算——论文的「端侧可行」一段必须承认这一点，
   并说明缓解手段（膜电位量化到 int8、按层复用 buffer、只在激活层保留）。

3. **精度这一栏现在不能拿来当卖点**：ANN 臂的 JEPA 预测损失塌到 0.0026（SNN 臂是 0.11），
   说明在这个合成任务上「预测被掩码块的 EMA 目标」对稠密网络太容易，表征反而不如脉冲那支有信息。
   这是 toy 任务的退化，不是「SNN 比 ANN 强」的证据。真实数据集（DVS128 / CIFAR10-DVS）上重跑，
   预期是 ANN 精度更高、SNN 能耗更低，两条曲线交叉——那才是论文要的 Pareto 图。

## 下一步

- 真实数据集上把这张表重跑一遍（M1 里程碑），ANN 臂同时作为精度上界；
- 加第三臂：**同精度下的 ANN**（把 ANN 缩到与 SNN 同精度）——这才是公平的能效比较，
  现在比的是「同参数」，审稿人一定会问「同精度」。
- 膜电位 int8 量化后重测内存，把 108 KB 压下去，否则端侧叙事站不住。
