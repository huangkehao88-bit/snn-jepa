"""脉冲驱动 Transformer 骨干（v2，SDT 顺序）。

v1 → v2 改了什么，为什么必须改
------------------------------
v1 的顺序是 `LayerNorm → Linear → LIF`：Linear 吃的是稠密浮点，脉冲只发生在
残差累加处。实测 `spike_layer_frac = 0.00`、`energy_ratio_vs_ann = 1.00`——
脉冲根本没落到算力上，等于花 SNN 的训练成本，报 ANN 的能耗。

v2 换成 SDT（Zhou et al., 2023）的顺序 `LayerNorm → LIF → Linear`：
Linear 的输入就是 0/1 脉冲，乘加退化为「按非零输入折算的稀疏累加」（SOP）。
代价是训练更难，收益是能耗数字第一次能站住。

仍然保留稠密的部分（论文里必须写清，不能含糊）
----------------------------------------------
1. softmax 注意力里的两处 matmul（q@k^T、attn@v）：q/k/v 是线性层输出的浮点。
2. 注意力输出到 proj 之间不做脉冲：attn@v 是 softmax 加权平均，幅值比
   LayerNorm 后的张量小一个量级，此处强行 LIF 会整层不发放、proj 变成死层。
3. patch tokenizer 的第一层投影（输入是事件计数特征，不是脉冲）。
这三处都按稠密 MAC 记账，`spike_layer_frac` 会把它们算进分母，不会虚报。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..eval.ops import current_counter
from .lif import LIF


class SpikeBlock(nn.Module):
    """SDT 顺序：LayerNorm → LIF → Linear，Linear 的输入是 0/1 脉冲。"""

    def __init__(self, dim: int, heads: int, mlp_ratio: float = 2.0,
                 tau: float = 2.0, threshold: float = 1.0, alpha: float = 2.0,
                 dropout: float = 0.0):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim={dim} 必须能被 heads={heads} 整除")
        self.heads = heads

        self.norm1 = nn.LayerNorm(dim)
        self.lif_qkv = LIF(tau, threshold, alpha)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.lif_mlp = LIF(tau, threshold, alpha)
        hidden = int(dim * mlp_ratio)
        self.fc1 = nn.Linear(dim, hidden)
        # fc1 的输出幅值很小（脉冲输入 → 稀疏累加，量级 ~0.2），不归一化的话
        # LIF 几乎不发放，fc2 直接退化成死层。这一层 Norm 是必要条件，不是装饰。
        self.norm_h = nn.LayerNorm(hidden)
        self.lif_hidden = LIF(tau, threshold, alpha)
        self.fc2 = nn.Linear(hidden, dim)

        self.drop = nn.Dropout(dropout)

    def forward(self, x, state: dict | None = None, key_padding_mask=None):
        b, n, c = x.shape
        st = dict(state or {})

        # ---- 脉冲自注意力 ----
        s, st["qkv"] = self.lif_qkv(self.norm1(x), st.get("qkv"))
        qkv = self.qkv(s).reshape(b, n, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)

        attn = (q @ k.transpose(-2, -1)) * (c // self.heads) ** -0.5
        if key_padding_mask is not None:
            attn = attn.masked_fill(
                key_padding_mask[:, None, None, :], float("-inf"))
        attn = attn.softmax(dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, n, c)

        # 两处 matmul 不在 nn.Linear 里，hooks 抓不到，手工记账。
        # q/k/v 是稠密浮点（softmax 注意力），所以如实记 MAC，不记 SOP。
        cnt = current_counter()
        if cnt is not None:
            macs = b * n * n * c        # (b,h,n,d) @ (b,h,d,n) 的乘加数
            cnt.note(macs, k)           # q @ k^T
            cnt.note(macs, v)           # attn @ v

        # 注意力输出保持稠密（见模块 docstring 第 2 条），proj 记稠密 MAC
        x = x + self.proj(self.drop(out))

        # ---- 脉冲 MLP：fc1 / fc2 的输入都是 0/1 脉冲 ----
        s2, st["mlp"] = self.lif_mlp(self.norm2(x), st.get("mlp"))
        h, st["hidden"] = self.lif_hidden(self.norm_h(self.fc1(s2)),
                                          st.get("hidden"))
        x = x + self.fc2(h)

        # 可微发放率：rate_weight 由此拿到梯度（v1 用 .item() 把它变成了常数）
        rate = 0.5 * (s.mean() + h.mean())
        return x, st, rate


class SpikeViT(nn.Module):
    """把 token 序列按 SNN 时间步展开，输出平均发放率特征。"""

    def __init__(self, dim: int = 96, depth: int = 2, heads: int = 4,
                 mlp_ratio: float = 2.0, tau: float = 2.0,
                 threshold: float = 1.0, steps: int = 2, dropout: float = 0.0,
                 alpha: float = 2.0):
        super().__init__()
        self.steps = steps
        self.blocks = nn.ModuleList([
            SpikeBlock(dim, heads, mlp_ratio, tau, threshold, alpha, dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim)
        self._last_rate: float = 0.0
        self._rate_tensor: torch.Tensor | None = None

    def forward(self, tokens: torch.Tensor, valid: torch.Tensor | None = None):
        b, n, c = tokens.shape
        x = tokens
        states: list[dict | None] = [None] * len(self.blocks)
        spikes_sum = torch.zeros_like(tokens)
        rate = tokens.new_zeros(())

        pad_mask = None
        if valid is not None:
            pad_mask = ~valid  # True 表示该位置无效
            # 全被掩掉的行会 softmax 出 NaN，至少保留第一个 key
            all_masked = pad_mask.all(dim=1, keepdim=True)
            if all_masked.any():
                pad_mask = pad_mask & ~all_masked

        for _ in range(self.steps):
            for i, blk in enumerate(self.blocks):
                x, states[i], r = blk(x, states[i], pad_mask)
                rate = rate + r
            cnt = current_counter()
            if cnt is not None:
                cnt.note_step()
            spikes_sum = spikes_sum + (x > 0).to(x.dtype)

        n_paths = max(self.steps * len(self.blocks), 1)
        self._rate_tensor = rate / n_paths
        self._last_rate = float(self._rate_tensor.detach().item())
        return self.norm(spikes_sum / self.steps)

    @property
    def last_rate(self) -> float:
        return self._last_rate

    @property
    def rate_tensor(self) -> torch.Tensor:
        """可微发放率，供 JEPA 的 rate_weight 正则使用。"""
        return self._rate_tensor if self._rate_tensor is not None else torch.zeros(())
