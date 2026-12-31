"""LIF 神经元 + 代理梯度。

状态显式传入传出（v），这样才能在时间步之间复用膜电位；
不要用 register_buffer 存状态，否则多卡/多步会串。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from ..eval.ops import current_counter


class _SpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, v_minus_thr: torch.Tensor, alpha: float):
        ctx.save_for_backward(v_minus_thr)
        ctx.alpha = alpha
        return (v_minus_thr >= 0).to(v_minus_thr.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (v_minus_thr,) = ctx.saved_tensors
        alpha = ctx.alpha
        # 分段线性代理梯度：|x| < 1/alpha 内梯度为 alpha
        grad = alpha * (v_minus_thr.abs() < 1.0 / alpha).to(v_minus_thr.dtype)
        return grad_output * grad, None


def spike_fn(v_minus_thr: torch.Tensor, alpha: float = 2.0) -> torch.Tensor:
    return _SpikeFn.apply(v_minus_thr, alpha)


class LIF(nn.Module):
    """v <- v * (1 - 1/tau) + x；过阈发放并软重置。"""

    def __init__(self, tau: float = 2.0, threshold: float = 1.0, alpha: float = 2.0):
        super().__init__()
        self.decay = 1.0 - 1.0 / tau
        self.threshold = threshold
        self.alpha = alpha

    def forward(self, x: torch.Tensor, v: torch.Tensor | None = None):
        if v is None:
            v = torch.zeros_like(x)
        v = v * self.decay + x
        s = spike_fn(v - self.threshold, self.alpha)
        v = v - s * self.threshold

        cnt = current_counter()
        if cnt is not None:
            # 膜电位是跨时间步驻留的状态，按层取峰值；脉冲按 1 bit 计
            cnt.note_membrane(id(self), v.numel())
            cnt.max_spike = max(cnt.max_spike, s.numel())
        return s, v