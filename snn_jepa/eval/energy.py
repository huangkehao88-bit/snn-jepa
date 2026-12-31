"""能耗/算子统计的对外入口。

用法：
    from snn_jepa.eval.energy import measure_ops
    eff = measure_ops(model, events, mask)
    # eff['mul_g'], eff['add_g'], eff['energy_mj_45nm'], eff['energy_ratio_vs_ann'] ...

口径细节见 `ops.py` 顶部注释（按 T 累计、分列乘加、三项内存、45nm 常数）。
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .ops import OpCounter, active_counter


def _linear_hook(counter: OpCounter):
    def fn(module: nn.Module, inp, _out):
        x = inp[0]
        if not torch.is_tensor(x) or x.dim() < 2:
            return
        tokens = x.numel() // x.shape[-1]
        macs = tokens * module.in_features * module.out_features
        counter.note(macs, x)
    return fn


def _conv_hook(counter: OpCounter):
    def fn(module: nn.Module, inp, out):
        x = inp[0]
        if not torch.is_tensor(x):
            return
        macs = out.numel() * (module.in_channels // module.groups) * \
            module.kernel_size[0] * module.kernel_size[1]
        counter.note(macs, x)
    return fn


def count_weights(model: nn.Module, counter: OpCounter) -> int:
    n = sum(p.numel() for p in model.parameters())
    counter.weight_elems = n
    return n


@torch.no_grad()
def measure_ops(model: nn.Module, events: torch.Tensor, mask: torch.Tensor,
                counter: OpCounter | None = None) -> dict:
    """跑一次前向，返回「按 T 累计」的算子与内存统计（默认按单样本折算）。"""
    counter = counter or OpCounter()
    handles = []
    for m in model.modules():
        if isinstance(m, nn.Linear):
            handles.append(m.register_forward_hook(_linear_hook(counter)))
        elif isinstance(m, nn.Conv2d):
            handles.append(m.register_forward_hook(_conv_hook(counter)))

    n_params = count_weights(model, counter)
    counter.note_batch(events.shape[0])

    was_training = model.training
    model.eval()
    # 只统计推理路径：JEPA 的 embed() 只有 online 编码器，
    # 不含 EMA 目标编码器与 predictor（那两个只在训练时存在）。
    infer = getattr(model, "embed", None) or model.forward
    try:
        with active_counter(counter):
            infer(events, mask)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return counter.summary(n_params)


def estimate_sops(model: nn.Module, events: torch.Tensor, mask: torch.Tensor) -> dict:
    """旧名字，保持兼容；等价于 measure_ops。"""
    return measure_ops(model, events, mask)
