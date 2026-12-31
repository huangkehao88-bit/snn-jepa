"""稠密 ANN 基线骨干：与 SpikeViT 同深同宽同结构，只把「脉冲」换成 GELU。

为什么需要它
------------
`measure_ops` 里的 `ann_energy` 是「同一套结构若全按稠密 MAC 算」的**假设值**。
论文主表要的是**实测对照**：同一份数据、同一套训练步数、同一个线性探针，
一个 SNN 臂一个 ANN 臂，各自给出精度与能耗，才构成真正的 Pareto 前沿。

设计约束（否则对照不成立）
--------------------------
1. 层数与形状必须和 SpikeViT 一一对应：qkv / proj / fc1 / fc2、LayerNorm、残差。
2. 注意力写法必须相同（手写 matmul，不打 nn.MultiheadAttention），
   否则 MAC 记账的分母不一样，「同结构」就是假的。
3. 不引入额外参数（不加可学习温度、不加 BN），参数量应与 SNN 臂几乎相同。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..eval.ops import current_counter


class DenseBlock(nn.Module):
    """与 SpikeBlock 同构的稠密块：LayerNorm → Linear → GELU。"""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0,
                 dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} 必须能被 heads={heads} 整除")
        self.heads = heads

        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

        self.drop = nn.Dropout(dropout)

    def forward(self, x, state=None, key_padding_mask=None):
        b, n, c = x.shape

        qkv = self.qkv(self.norm1(x)).reshape(b, n, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        attn = (q @ k.transpose(-2, -1)) * (c // self.heads) ** -0.5
        if key_padding_mask is not None:
            attn = attn.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf"))
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)

        cnt = current_counter()
        if cnt is not None:
            macs = b * n * n * c
            cnt.note(macs, k)
            cnt.note(macs, v)

        x = x + self.proj(self.drop(out))
        x = x + self.fc2(self.act(self.fc1(self.norm2(x))))
        return x, state, x.new_zeros(())


class DenseViT(nn.Module):
    """与 SpikeViT 同形的稠密编码器（参数量、MAC 数都对齐）。"""

    def __init__(self, dim: int = 96, depth: int = 2, heads: int = 4,
                 mlp_ratio: float = 2.0, steps: int = 2, dropout: float = 0.0,
                 **_ignored):
        super().__init__()
        self.steps = steps
        self.blocks = nn.ModuleList([
            DenseBlock(dim, heads, mlp_ratio, dropout) for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self._last_rate = 0.0
        self._rate_tensor = torch.zeros(())

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor | None = None):
        x = tokens
        states = [None] * len(self.blocks)

        pad_mask = None
        if valid is not None:
            pad_mask = ~valid
            all_masked = pad_mask.all(dim=1, keepdim=True)
            if all_masked.any():
                pad_mask = pad_mask & ~all_masked

        for _ in range(self.steps):
            for i, blk in enumerate(self.blocks):
                x, states[i], _ = blk(x, states[i], pad_mask)
            cnt = current_counter()
            if cnt is not None:
                cnt.note_step()

        return self.norm(x)

    @property
    def last_rate(self) -> float:
        return 0.0

    @property
    def rate_tensor(self) -> torch.Tensor:
        return self._rate_tensor
