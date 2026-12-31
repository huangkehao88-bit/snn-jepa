"""冒烟测试：不依赖数据集，验证形状、反向传播与统计口径。

    python -m pytest -q      （或 python tests/test_smoke.py）
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from snn_jepa.data.events import SyntheticEventDataset, collate_events
from snn_jepa.eval.energy import measure_ops
from snn_jepa.models.jepa import JEPA
from snn_jepa.utils.config import load_config


def tiny_cfg(steps: int = 2):
    cfg = load_config(["x", "--config", "configs/p1_jepa_toy.yaml"])
    cfg["data"].update(batch_size=2, height=32, width=32, bins=4, patch=8)
    cfg["model"].update(dim=32, depth=1, heads=2, steps=steps)
    return cfg


def tiny_batch(cfg):
    ds = SyntheticEventDataset(4, cfg["data"]["num_classes"],
                               cfg["data"]["height"], cfg["data"]["width"], seed=0)
    return collate_events([ds[i] for i in range(2)])


def test_forward_backward():
    cfg = tiny_cfg()
    batch = tiny_batch(cfg)

    model = JEPA(cfg)
    out = model(batch["events"], batch["mask"])
    assert torch.isfinite(out["loss"]), "loss 不是有限值"
    out["loss"].backward()

    grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
    assert grads, "编码器没有拿到梯度"


def test_target_ema():
    cfg = tiny_cfg()
    model = JEPA(cfg)
    with torch.no_grad():  # 先扰动 online 编码器，EMA 才会有变化
        for p in model.encoder.parameters():
            p.add_(0.1)
    before = [p.clone() for p in model.target_encoder.parameters()]
    model.update_target(0.5)
    after = list(model.target_encoder.parameters())
    assert any(not torch.allclose(b, a) for b, a in zip(before, after))


def test_measure_ops_fields():
    cfg = tiny_cfg()
    batch = tiny_batch(cfg)
    model = JEPA(cfg)
    eff = measure_ops(model, batch["events"], batch["mask"])

    for key in ("params_m", "t_steps", "mul_g", "add_g", "macs_g", "energy_mj_45nm",
                "ann_energy_mj_45nm", "energy_ratio_vs_ann", "spike_density",
                "spike_layer_frac", "weight_mem_kb", "act_mem_kb", "mem_pot_kb",
                "spike_mem_kb", "total_mem_kb"):
        assert key in eff, f"缺少统计项 {key}"

    assert eff["t_steps"] == cfg["model"]["steps"], "时间步没被记全"
    assert eff["mul_g"] > 0 and eff["add_g"] > 0, "乘加次数应为正"
    assert eff["energy_mj_45nm"] > 0
    assert eff["mem_pot_kb"] > 0, "膜电位内存没统计到"


def test_ops_scale_with_steps():
    """T 翻倍，累计的乘加次数应翻倍（Deng 2020 的口径核心）。"""
    cfg = tiny_cfg(steps=2)
    batch = tiny_batch(cfg)
    model = JEPA(cfg)

    e2 = measure_ops(model, batch["events"], batch["mask"])
    model.encoder.steps = 4
    e4 = measure_ops(model, batch["events"], batch["mask"])

    assert e4["t_steps"] == 4
    ratio = e4["add_g"] / max(e2["add_g"], 1e-9)
    assert 1.7 < ratio < 2.3, f"T 翻倍但加法数比值为 {ratio:.2f}，累计口径有问题"


def test_spike_branch_accounting():
    """脉冲输入的层必须记成 SOP（只有加法），否则口径回到「脉冲=省电」的老问题。"""
    from snn_jepa.eval.energy import measure_ops
    from snn_jepa.eval.ops import OpCounter
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 4)

        def embed(self, events, mask):  # 直接喂 0/1 脉冲
            return self.fc(events)

    x = (torch.rand(4, 8) > 0.5).float()   # 密度约 0.5 的脉冲
    net = Net()
    counter = OpCounter()
    eff = measure_ops(net, x, None, counter=counter)

    assert eff["spike_layer_frac"] == 1.0, "脉冲输入没被识别"
    assert 0.3 < eff["spike_density"] < 0.7
    assert counter.mul == 0, "脉冲层不该有乘法"
    expect = 4 * 8 * 4 * float((x != 0).float().mean())
    assert abs(counter.spike_pairs - expect) < 1e-6, "SOP 折算不对"
    assert eff["energy_ratio_vs_ann"] < 0.5, "脉冲层应显著便宜于稠密 MAC"


def test_memory_not_scaled_by_steps():
    """膜电位是驻留状态，不该随 T 线性增长。"""
    cfg = tiny_cfg(steps=2)
    batch = tiny_batch(cfg)
    model = JEPA(cfg)
    e2 = measure_ops(model, batch["events"], batch["mask"])
    model.encoder.steps = 6
    e6 = measure_ops(model, batch["events"], batch["mask"])
    assert abs(e6["mem_pot_kb"] - e2["mem_pot_kb"]) < 1e-6, "膜电位被误乘了 T"


def test_encoder_linears_see_spikes():
    """回归护栏：编码器里每个 Linear 的输入都必须是 0/1 脉冲。

    v1 曾是 LayerNorm→Linear→LIF，Linear 吃稠密浮点，代价是
    spike_layer_frac=0.00、energy_ratio_vs_ann=1.00——脉冲没落到算力上。
    这条测试就是防止结构被改回去还浑然不觉。
    """
    import torch.nn as nn
    from snn_jepa.eval.ops import is_spike

    cfg = tiny_cfg()
    batch = tiny_batch(cfg)
    model = JEPA(cfg)

    names = {id(m): n for n, m in model.encoder.named_modules()}
    seen, dense_layers = 0, set()

    def hook(m, inp, _out):
        nonlocal seen
        seen += 1
        if not is_spike(inp[0]):
            dense_layers.add(names[id(m)].split(".")[-1])

    handles = [m.register_forward_hook(hook)
               for m in model.encoder.modules() if isinstance(m, nn.Linear)]
    try:
        tokens, _coords, valid = model.tokenizer(batch["events"], batch["mask"])
        model.encoder(tokens, valid)
    finally:
        for h in handles:
            h.remove()

    assert seen, "编码器里没找到 Linear"
    # 唯一允许吃稠密输入的是注意力之后的 proj（见 spike_vit.py docstring 第 2 条）；
    # qkv / fc1 / fc2 一旦退回稠密，就说明结构又滑回 v1 了。
    assert dense_layers <= {"proj"}, f"这些层仍吃稠密浮点输入：{sorted(dense_layers)}"


def test_spike_energy_below_ann():
    """端到端口径：编码器的脉冲覆盖率要过半，整体能耗要明显低于同结构稠密 ANN。"""
    cfg = tiny_cfg()
    batch = tiny_batch(cfg)
    model = JEPA(cfg)
    eff = measure_ops(model, batch["events"], batch["mask"])

    assert eff["spike_layer_frac"] > 0.5, \
        f"脉冲覆盖率只有 {eff['spike_layer_frac']:.2f}，脉冲没落到算力上"
    assert 0.0 < eff["spike_density"] < 1.0, "脉冲密度未统计到"
    assert eff["energy_ratio_vs_ann"] < 0.5, \
        f"能耗比 {eff['energy_ratio_vs_ann']:.2f}，没体现出 SNN 的稀疏收益"
    assert eff["add_over_mul"] > 1.0, "脉冲层应当「加多乘少」"



def test_frames_to_events():
    """帧栈 (T,2,H,W) → 事件，坐标落在画布内、t 落在 [0,1]、极性为 ±1。"""
    import numpy as np
    from snn_jepa.data.events import frames_to_events

    frames = np.zeros((4, 2, 8, 8), dtype=np.float32)
    frames[0, 0, 1, 2] = 3.0      # 正极性
    frames[2, 1, 5, 6] = 1.0      # 负极性
    ev = frames_to_events(frames)

    assert ev.shape == (2, 4), ev.shape
    assert torch.allclose(ev[0], torch.tensor([0.125, 2.0, 1.0, 1.0])), ev[0]
    assert torch.allclose(ev[1], torch.tensor([0.625, 6.0, 5.0, -1.0])), ev[1]


def test_npy_dataset_end_to_end():
    """磁盘数据集（逐样本 npz + 大 npy 两种排布）都能读、能进 JEPA 前向。"""
    import tempfile

    import numpy as np
    from snn_jepa.data.events import NpyEventDataset

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "train").mkdir()
        (root / "test").mkdir()
        for split, n in (("train", 4), ("test", 2)):
            for i in range(n):
                frames = np.zeros((2, 2, 32, 32), dtype=np.float32)
                frames[0, 0, i, i + 1] = 1.0
                frames[1, 1, 8 - i, 9 - i] = 1.0
                np.savez_compressed(root / split / f"s{i}_{i % 2}.npz", frames=frames)

        ds = NpyEventDataset(root, split="train", height=32, width=32, max_events=16)
        assert len(ds) == 4, len(ds)
        item = ds[0]
        assert item["events"].shape == (2, 4)     # 每个样本 2 条事件（正/负极性各一）
        assert item["label"] == 0, item["label"]
        t = item["events"][:, 0]
        assert 0.0 <= float(t.min()) and float(t.max()) <= 1.0, "t 没归一化到 [0,1]"

        # 大 npy：(N, M, 4)，填充行 t=-1 应被丢掉
        big = np.full((3, 8, 4), -1.0, dtype=np.float32)
        big[:, :3] = np.array([0.1, 2.0, 3.0, 1.0], dtype=np.float32)
        np.save(root / "big.npy", big)
        np.save(root / "big_labels.npy", np.array([0, 1, 0]))
        ds2 = NpyEventDataset(root / "big.npy", split="train", height=32, width=32)
        assert len(ds2) == 2, len(ds2)            # 3 条里留 2 条训练
        assert ds2[0]["events"].shape == (3, 4), ds2[0]["events"].shape
        assert ds2[0]["label"] == 0
        ds2.close()                               # 放掉 memmap，否则 Windows 删不掉临时目录

        # 两种排布都要能进模型
        cfg = tiny_cfg()
        cfg["data"].update(source="npy", root=str(root), height=32, width=32,
                           patch=8, num_classes=2)
        batch = collate_events([ds[0], ds[1]])
        out = JEPA(cfg)(batch["events"], batch["mask"])
        assert torch.isfinite(out["loss"]), "npy 数据没能跑出有限 loss"


if __name__ == "__main__":
    test_forward_backward()
    test_target_ema()
    test_measure_ops_fields()
    test_ops_scale_with_steps()
    test_spike_branch_accounting()
    test_memory_not_scaled_by_steps()
    test_encoder_linears_see_spikes()
    test_spike_energy_below_ann()
    test_frames_to_events()
    test_npy_dataset_end_to_end()
    print("smoke ok")
