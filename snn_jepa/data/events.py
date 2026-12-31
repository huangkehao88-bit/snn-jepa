"""事件数据：合成流（开箱即跑）、npy/h5 读取接口。

事件统一表示：float32 张量 (N, 4) = [t, x, y, p]
  t: 0~1 归一化时间；x,y: 像素坐标；p: +1 / -1 极性
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticEventDataset(Dataset):
    """移动亮点事件流，类别 = 运动速度档位（仅用于跑通流程）。"""

    def __init__(self, num_samples: int = 256, num_classes: int = 10,
                 height: int = 48, width: int = 48, events_per_sample: int = 320,
                 seed: int = 0):
        self.n = num_samples
        self.num_classes = num_classes
        self.h, self.w = height, width
        self.m = events_per_sample
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(self.rng.integers(1 << 30))
        label = idx % self.num_classes
        # 速度档位在 [0.05, 0.45] 之间均匀铺开，类别越少越好分
        speed = 0.05 + 0.40 * label / max(self.num_classes - 1, 1)
        theta = rng.uniform(0, 2 * np.pi)
        x0, y0 = rng.uniform(0.25, 0.75, size=2) * [self.w, self.h]

        t = np.sort(rng.uniform(0, 1, self.m))
        x = x0 + np.cos(theta) * speed * self.w * t + rng.normal(0, 0.6, self.m)
        y = y0 + np.sin(theta) * speed * self.h * t + rng.normal(0, 0.6, self.m)
        x = np.clip(x, 0, self.w - 1)
        y = np.clip(y, 0, self.h - 1)
        p = rng.choice([-1.0, 1.0], size=self.m)

        events = np.stack([t, x, y, p], axis=1).astype(np.float32)
        return {"events": torch.from_numpy(events), "label": int(label)}


def collate_events(batch: list[dict]):
    """把变长事件流 pad 成 (B, Nmax, 4) + mask。"""
    lengths = [b["events"].shape[0] for b in batch]
    nmax = max(lengths)
    b = len(batch)
    ev = torch.zeros(b, nmax, 4)
    mask = torch.zeros(b, nmax, dtype=torch.bool)
    labels = torch.zeros(b, dtype=torch.long)
    for i, item in enumerate(batch):
        n = lengths[i]
        ev[i, :n] = item["events"]
        mask[i, :n] = True
        labels[i] = item["label"]
    return {"events": ev, "mask": mask, "label": labels}


def load_npy_events(path: str | Path) -> torch.Tensor:
    """读取 (N,4) 或结构化数组格式的事件文件。"""
    arr = np.load(path)
    if arr.dtype.names:
        cols = [arr[n] for n in ("t", "x", "y", "p")]
        arr = np.stack(cols, axis=1)
    return torch.as_tensor(arr, dtype=torch.float32)


def load_h5_events(path: str | Path, dt: float | None = None):
    """Gen1 / 1Mpx 的 HDF5 读取（需 h5py + 数据集字段名按官方格式）。

    返回 [(events, boxes)] 列表；dt 为切片时长（微秒），None 表示不切。
    """
    import h5py  # 延迟导入，避免 toy 流程强依赖

    out = []
    with h5py.File(path, "r") as f:
        ev = f["events"]
        t = ev["t"][:]
        x = ev["x"][:]
        y = ev["y"][:]
        p = ev["p"][:]
        if dt is None:
            out.append((torch.stack([torch.as_tensor(c, dtype=torch.float32)
                                     for c in (t, x, y, p)], dim=1), None))
        else:
            for begin in range(int(t.min()), int(t.max()), int(dt)):
                sel = (t >= begin) & (t < begin + dt)
                if sel.sum() == 0:
                    continue
                out.append((torch.stack([torch.as_tensor(c[sel], dtype=torch.float32)
                                         for c in (t, x, y, p)], dim=1), None))
    return out