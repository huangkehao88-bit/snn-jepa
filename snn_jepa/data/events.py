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


def frames_to_events(frames, height: int | None = None,
                     width: int | None = None) -> torch.Tensor:
    """帧栈 (T, 2, H, W) → 事件 (M, 4)，p = +1 对应通道 0。

    spikingjelly 的 `integral` 表示就是这个形状：把事件按时间箱累加成两通道
    计数图。反过来转回事件等价于按「像素是否被触发」的 0/1 掩码重建，
    时间戳取箱中心——够做 SSL 预训练，但不是原始微秒级精度。
    """
    f = np.asarray(frames)
    if f.ndim != 4 or f.shape[1] != 2:
        raise ValueError(f"帧栈形状应为 (T,2,H,W)，收到 {f.shape}")
    t_steps, _, h, w = f.shape
    hh = int(height or h)
    ww = int(width or w)
    chunks = []
    for ti in range(t_steps):
        t_val = (ti + 0.5) / t_steps
        for ch in (0, 1):
            ys, xs = np.nonzero(f[ti, ch] > 0)
            if xs.size == 0:
                continue
            chunks.append(np.stack([
                np.full(xs.size, t_val, dtype=np.float32),
                np.clip(xs, 0, ww - 1).astype(np.float32),
                np.clip(ys, 0, hh - 1).astype(np.float32),
                np.full(xs.size, 1.0 if ch == 0 else -1.0, dtype=np.float32),
            ], axis=1))
    if not chunks:
        return torch.zeros(0, 4, dtype=torch.float32)
    return torch.from_numpy(np.concatenate(chunks, axis=0))


def raw_to_events(arr, height: int | None = None,
                  width: int | None = None) -> torch.Tensor:
    """原始事件 (M, 4) = [t, x, y, p] → 归一化 t、裁剪坐标。

    t < 0 的行视为填充（变长事件流补到定长时的常见做法），直接丢弃。
    """
    a = np.asarray(arr, dtype=np.float32).reshape(-1, 4)
    if a.shape[0] and (a[:, 0] < 0).any():
        a = a[a[:, 0] >= 0]
    if a.shape[0] == 0:
        return torch.zeros(0, 4, dtype=torch.float32)
    t = a[:, 0]
    lo, hi = float(t.min()), float(t.max())
    t = (t - lo) / (hi - lo) if hi > lo else np.zeros_like(t)
    x, y = a[:, 1], a[:, 2]
    if width:
        x = np.clip(x, 0, width - 1)
    if height:
        y = np.clip(y, 0, height - 1)
    p = np.where(a[:, 3] > 0, 1.0, -1.0).astype(np.float32)
    return torch.from_numpy(np.stack([t, x, y, p], axis=1).astype(np.float32))


class NpyEventDataset(Dataset):
    """磁盘事件数据集（DVS128 / CIFAR10-DVS / N-MNIST 等）。

    三种排布都支持：
      1. `<root>/<split>/<name>_<label>.npz`（或 .npy），逐样本一文件
      2. 上述文件统一放 `<root>/`，同目录给 `labels.npy`（与文件字典序同序）
      3. 大文件：`<root>/train.npy` + `<root>/test.npy`（各为 `(N, M, 4)` 原始事件或
         `(N, T, 2, H, W)` 帧栈，标签读 `train_labels.npy` / `test_labels.npy` 或
         `labels.npy`）；也可以直接把某个 `.npy` 当 root，此时按 `test_frac` 切分

    单样本内容可以是 (T,2,H,W) 帧栈或 (M,4) 原始事件，自动识别。
    `split` 只有在没有 `<root>/train`、`<root>/test` 子目录时才按比例切。
    """

    def __init__(self, root: str | Path, split: str = "train",
                 height: int = 64, width: int = 64,
                 max_events: int | None = None, seed: int = 0,
                 test_frac: float = 0.2):
        self.root = Path(root)
        self.split = split
        self.h, self.w = int(height), int(width)
        self.max_events = max_events
        self.seed = seed
        self._big = None
        self._files: list[Path] = []
        pre_split = False

        if not self.root.exists():
            raise FileNotFoundError(f"找不到数据目录 {self.root}")

        # `<root>/train.npy` + `<root>/test.npy` 这种大文件排布：直接按 split 取文件，
        # 文件内部不再二次切分
        split_file = self.root / f"{split}.npy"
        if self.root.is_dir() and split_file.is_file():
            self.root = split_file
            pre_split = True

        if self.root.is_file():                      # 情形 3
            # 小文件直接进内存（memmap 在 Windows 上会锁文件，删目录时很烦）；
            # 只有超过 512 MB 才开 memmap，避免大文件把内存吃光
            big_enough = self.root.stat().st_size > 512 * 1024 * 1024
            self._big = np.load(self.root, mmap_mode="r" if big_enough else None)
            if self._big.ndim not in (2, 3, 4):
                raise ValueError(
                    f"大 npy 应为 (N,M,4) 或 (N,T,2,H,W)，收到 {self._big.shape}")
            sidecar = self._sidecar(self.root.parent, self.root.stem)
            n = len(self._big)
            idx = np.arange(n)
            if not pre_split:
                n_test = max(int(round(n * test_frac)), 1) if n > 1 else 0
                idx = idx[n - n_test:] if split == "test" else idx[:n - n_test]
            self._index = idx.tolist()
            self._labels = [int(sidecar[i]) if sidecar is not None else -1
                            for i in self._index]
            return

        use_sub = (self.root / "train").is_dir() or (self.root / "test").is_dir()
        base = self.root / split if use_sub else self.root
        if not base.is_dir():
            raise FileNotFoundError(f"缺少 {base}（split={split}）")
        files = sorted(p for p in base.iterdir()
                       if p.suffix.lower() in (".npz", ".npy") and p.name != "labels.npy")
        if not files:
            raise FileNotFoundError(f"{base} 下没有 .npz/.npy 样本")

        sidecar = self._sidecar(base)
        if not use_sub:
            n = len(files)
            n_test = max(int(round(n * test_frac)), 1) if n > 1 else 0
            files = files[n - n_test:] if split == "test" else files[:n - n_test]

        self._files = files
        self._index = list(range(len(files)))
        self._labels = [int(sidecar[i]) if sidecar is not None else self._label_from_name(f)
                        for i, f in enumerate(files)]

    # ---- 内部工具 ----
    @staticmethod
    def _sidecar(base: Path, stem: str | None = None):
        """标签旁文件：`labels.npy`，或 `<stem>_labels.npy`（train.npy → train_labels.npy）。"""
        names = ["labels.npy"] + ([f"{stem}_labels.npy"] if stem else [])
        for name in names:
            p = base / name
            if p.exists():
                return np.load(p)
        return None

    @staticmethod
    def _label_from_name(path: Path) -> int:
        tail = path.stem.rsplit("_", 1)[-1]
        try:
            return int(tail)
        except ValueError:
            raise ValueError(
                f"{path.name} 没有 `_<label>` 后缀，且同目录没有 labels.npy；"
                "请重命名成 `xxx_3.npz` 或补一个 labels.npy") from None

    def __len__(self) -> int:
        return len(self._index)

    def close(self) -> None:
        """释放 memmap（Windows 上不释放会锁住文件，删不掉目录）。"""
        mm = getattr(self._big, "_mmap", None)
        if mm is not None:
            mm.close()
        self._big = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __getitem__(self, idx: int):
        i = self._index[idx]
        obj = self._big[i] if self._big is not None else np.load(self._files[i])
        try:
            arr = self._pick_array(obj)
            arr = np.asarray(arr)
            if arr.ndim == 4:
                ev = frames_to_events(arr, self.h, self.w)
            elif arr.ndim == 2 and arr.shape[1] == 4:
                ev = raw_to_events(arr, self.h, self.w)
            else:
                raise ValueError(
                    f"样本形状 {arr.shape} 无法识别，应为 (T,2,H,W) 或 (M,4)")
        finally:
            if hasattr(obj, "close"):
                obj.close()
        ev = self._subsample(ev, i)
        return {"events": ev, "label": self._labels[idx]}

    @staticmethod
    def _pick_array(obj):
        if isinstance(obj, np.lib.npyio.NpzFile):
            for key in ("events", "frames", "arr_0"):
                if key in obj.files:
                    return obj[key]
            return obj[obj.files[0]]
        return obj

    def _subsample(self, ev: torch.Tensor, i: int) -> torch.Tensor:
        if self.max_events and ev.shape[0] > self.max_events:
            g = np.random.default_rng((self.seed, i))
            sel = np.sort(g.choice(ev.shape[0], self.max_events, replace=False))
            ev = ev[torch.as_tensor(sel)]
        return ev


def build_dataset(cfg: dict, split: str = "train", n: int | None = None,
                  seed: int | None = None):
    """按 `data.source` 造数据集，训练/评测三个入口共用这一个函数。

    split="train" | "test"；`n` 只对合成数据有意义（真实数据由磁盘决定样本数）；
    `seed` 留空时取 `cfg["seed"]`（test 再 +2），需要固定历史数字的调用方显式传。
    """
    d = cfg["data"]
    src = d.get("source", "synthetic")
    if seed is None:
        seed = int(cfg.get("seed", 0)) + (2 if split == "test" else 0)

    if src == "synthetic":
        if n is None:
            n = 128 if split == "test" else int(
                d["batch_size"] * cfg["train"]["steps_per_epoch"] * cfg["train"]["epochs"] + 64)
        return SyntheticEventDataset(
            int(n), d["num_classes"], d["height"], d["width"], seed=int(seed))

    if src in ("npy", "npz"):
        if not d.get("root"):
            raise ValueError("data.source=npy 时必须给 data.root")
        return NpyEventDataset(
            d["root"], split=split, height=d["height"], width=d["width"],
            max_events=d.get("max_events"), seed=int(seed))

    raise ValueError(f"未知 data.source={src}（可选 synthetic | npy）")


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