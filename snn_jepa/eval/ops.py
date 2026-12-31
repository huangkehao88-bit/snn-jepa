"""算子与内存统计核心（Deng et al., Neural Networks 2020 的口径）。

为什么单独一个模块
------------------
`spike_vit.py` 的注意力 matmul、`lif.py` 的膜电位都需要往计数器里记账，
但它们不能反过来 import 模型（循环依赖），所以把「计数器」抽在这里，
模型侧只 import 这个纯 torch 的模块。

口径约定（写论文时要照抄这几条）
--------------------------------
1. **按时间步累计**：SNN 的成本 = Σ_t（每步成本），不是单步成本。
   实现方式是不做除法——hooks 和注意力记账每次调用都累加，模型跑 T 步就自然累计 T 次。
2. **分列乘法与加法**：稠密层记 1 乘 + 1 加（对应 ANN）；输入是 0/1 脉冲的层
   只记加法，且按「非零输入占比」折算（这就是 SOP 的严格定义）。
3. **能耗常数**用 Horowitz 45nm 32-bit 浮点单元：乘法 3.7 pJ、加法 0.9 pJ，
   于是稠密 MAC = 4.6 pJ，脉冲 SOP = 0.9 pJ，和 Deng 2020 的用法一致。
4. **内存分三项**：权重、激活峰值、膜电位（脉冲另计 1 bit）。
5. **不算 LIF 自身的乘加与 LayerNorm/softmax/GELU**（Deng 也把 soma 开销略去），
   论文里要在脚注写明，否则会被问。
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch

E_MUL_PJ = 3.7   # 45nm 32-bit 浮点乘
E_ADD_PJ = 0.9   # 45nm 32-bit 浮点加


def is_spike(x: torch.Tensor) -> bool:
    """输入是否已是 0/1 脉冲（决定这一层算 SOP 还是 MAC）。"""
    if not torch.is_tensor(x) or x.numel() == 0 or not x.is_floating_point():
        return False
    return bool(torch.all((x == 0) | (x == 1)))


@dataclass
class OpCounter:
    e_mul_pj: float = E_MUL_PJ
    e_add_pj: float = E_ADD_PJ
    w_bits: int = 32      # 权重位宽
    x_bits: int = 32      # 稠密激活/膜电位位宽
    s_bits: int = 1       # 脉冲位宽

    mul: float = 0.0          # 累计乘法次数（已按 T 累加）
    add: float = 0.0          # 累计加法次数（已按 T 累加）
    dense_mac: float = 0.0    # 若全部按稠密算的 MAC 总数（ANN 对照）
    binary_mac: float = 0.0   # 落在「脉冲输入层」里的 MAC 数
    spike_pairs: float = 0.0  # 脉冲输入层里真正发生的加法（= Σ 非零输入）

    t_steps: int = 0
    batch: int = 0
    weight_elems: int = 0
    max_act: int = 0          # 单层激活峰值元素数
    max_spike: int = 0        # 单层脉冲峰值元素数
    _mem_pot: dict = field(default_factory=dict)   # module id -> 膜电位元素数

    # ---------------- 记账接口 ----------------
    def note_dense(self, macs: float, x: torch.Tensor | None = None) -> None:
        """稠密输入层：按 ANN 口径记 1 乘 + 1 加。"""
        self.mul += macs
        self.add += macs
        self.dense_mac += macs
        if x is not None:
            self.max_act = max(self.max_act, int(x.numel()))

    def note_spike(self, macs: float, x: torch.Tensor) -> None:
        """0/1 脉冲输入层：只有加法，按非零占比折算。"""
        dens = float((x != 0).float().mean())
        self.add += macs * dens
        self.spike_pairs += macs * dens
        self.dense_mac += macs
        self.binary_mac += macs
        self.max_spike = max(self.max_spike, int(x.numel()))

    def note(self, macs: float, x: torch.Tensor | None = None) -> None:
        """自动判别这一层落在脉冲域还是稠密域。"""
        if x is not None and is_spike(x):
            self.note_spike(macs, x)
        else:
            self.note_dense(macs, x)

    def note_membrane(self, key, elems: int) -> None:
        """膜电位是跨时间步驻留的状态，按层取峰值，不乘 T。"""
        self._mem_pot[key] = max(self._mem_pot.get(key, 0), int(elems))

    def note_step(self) -> None:
        self.t_steps += 1

    def note_batch(self, b: int) -> None:
        self.batch = max(self.batch, int(b))

    # ---------------- 汇总 ----------------
    def memory_kb(self) -> dict:
        to_kb = lambda elems, bits: elems * bits / 8 / 1024
        return {
            "weight_mem_kb": to_kb(self.weight_elems, self.w_bits),
            "act_mem_kb": to_kb(self.max_act, self.x_bits),
            "mem_pot_kb": to_kb(sum(self._mem_pot.values()), self.x_bits),
            "spike_mem_kb": to_kb(self.max_spike, self.s_bits),
        }

    def summary(self, n_params: int, per_sample: bool = True) -> dict:
        div = max(self.batch, 1) if per_sample else 1
        mem = self.memory_kb()
        mem = {k: v / div for k, v in mem.items()} if per_sample else mem
        energy_pj = self.mul * self.e_mul_pj + self.add * self.e_add_pj
        # 全稠密对照：同一套结构若用普通 MAC 跑一遍需要的能耗
        ann_pj = self.dense_mac * (self.e_mul_pj + self.e_add_pj)
        return {
            "params_m": round(n_params / 1e6, 4),
            "t_steps": self.t_steps,
            "mul_g": round(self.mul / div / 1e9, 4),
            "add_g": round(self.add / div / 1e9, 4),
            "macs_g": round(self.dense_mac / div / 1e9, 4),
            # 脉冲域覆盖度：网络里有多少比例的 MAC 真的跑在 0/1 输入上
            "spike_layer_frac": round(self.binary_mac / max(self.dense_mac, 1), 4),
            # 脉冲域内部的发放密度（这才是严格意义的 spike 稀疏率）
            "spike_density": round(self.spike_pairs / max(self.binary_mac, 1), 4),
            "add_over_mul": round(self.add / max(self.mul, 1), 3),
            "energy_mj_45nm": round(energy_pj / div * 1e-9, 6),
            "ann_energy_mj_45nm": round(ann_pj / div * 1e-9, 6),
            # >1 表示比同结构稠密 ANN 更贵——这个数字要敢报
            "energy_ratio_vs_ann": round(energy_pj / max(ann_pj, 1e-9), 4),
            **{k: round(v, 1) for k, v in mem.items()},
            "total_mem_kb": round(sum(mem.values()), 1),
        }


_ACTIVE: OpCounter | None = None


@contextlib.contextmanager
def active_counter(counter: OpCounter):
    """进入统计上下文后，模型内部的注意力/LIF 会自动往 counter 记账。"""
    global _ACTIVE
    prev = _ACTIVE
    _ACTIVE = counter
    try:
        yield counter
    finally:
        _ACTIVE = prev


def current_counter() -> OpCounter | None:
    return _ACTIVE
