"""生成一个小的磁盘版事件数据集，用来在不联网的情况下把 `data.source=npy` 链路跑通。

两种排布各生成一份，覆盖 `NpyEventDataset` 的两条读取路径：

    data/demo_events/
    ├── frames/            # 逐样本 .npz，内容 (T, 2, H, W) 帧栈（spikingjelly integral 风格）
    │   ├── train/sample_00_0.npz ...
    │   └── test/...
    └── raw/               # 单个大 .npy，(N, M, 4) 原始事件 + labels.npy
        ├── train.npy  train_labels.npy
        └── test.npy   test_labels.npy

用法：
    python scripts/make_demo_dataset.py --out data/demo_events
    python scripts/make_demo_dataset.py --out data/demo_events --classes 3 --h 64 --w 64
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np


def moving_dot_frames(label: int, num_classes: int, steps: int, h: int, w: int,
                      events_per_bin: int, rng: np.random.Generator) -> np.ndarray:
    """按「速度档位」画一组帧栈，类别 = 运动速度（与合成数据集同一套语义）。"""
    speed = 0.05 + 0.40 * label / max(num_classes - 1, 1)
    theta = rng.uniform(0, 2 * np.pi)
    x0, y0 = rng.uniform(0.25, 0.75, size=2) * [w, h]

    frames = np.zeros((steps, 2, h, w), dtype=np.float32)
    for ti in range(steps):
        t0 = ti / steps
        for _ in range(events_per_bin):
            tt = t0 + rng.uniform(0, 1 / steps)
            x = int(np.clip(x0 + np.cos(theta) * speed * w * tt + rng.normal(0, 0.6), 0, w - 1))
            y = int(np.clip(y0 + np.sin(theta) * speed * h * tt + rng.normal(0, 0.6), 0, h - 1))
            frames[ti, rng.integers(0, 2), y, x] += 1.0
    return frames


def frames_to_raw(frames: np.ndarray) -> np.ndarray:
    """帧栈 → (M,4) 原始事件 [t(µs), x, y, p]，顺便造一份 raw 排布的数据。"""
    steps, _, h, w = frames.shape
    rows = []
    for ti in range(steps):
        for ch in (0, 1):
            ys, xs = np.nonzero(frames[ti, ch] > 0)
            if xs.size == 0:
                continue
            t = np.full(xs.size, (ti + 0.5) / steps * 1000.0)  # 假设 1000µs 窗口
            p = np.full(xs.size, 1 if ch == 0 else 0)
            rows.append(np.stack([t, xs, ys, p], axis=1))
    out = np.concatenate(rows, axis=0).astype(np.float32)
    return out[np.argsort(out[:, 0], kind="stable")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demo_events")
    ap.add_argument("--classes", type=int, default=3)
    ap.add_argument("--h", type=int, default=64)
    ap.add_argument("--w", type=int, default=64)
    ap.add_argument("--steps", type=int, default=4, help="帧栈时间箱数 T")
    ap.add_argument("--train", type=int, default=96)
    ap.add_argument("--test", type=int, default=32)
    ap.add_argument("--events-per-bin", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.out)
    rng = np.random.default_rng(args.seed)

    raw = {"train": ([], []), "test": ([], [])}
    for split, n in (("train", args.train), ("test", args.test)):
        d = root / "frames" / split
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            label = i % args.classes
            frames = moving_dot_frames(label, args.classes, args.steps,
                                       args.h, args.w, args.events_per_bin, rng)
            np.savez_compressed(d / f"sample_{i:03d}_{label}.npz", frames=frames)
            raw[split][0].append(frames_to_raw(frames))
            raw[split][1].append(label)

    for split in ("train", "test"):
        d = root / "raw"
        d.mkdir(parents=True, exist_ok=True)
        nmax = max(a.shape[0] for a in raw[split][0])
        # 大 npy 要求定长，补到同一长度：填充行 t = -1，读取时会被 raw_to_events 丢掉
        arr = np.full((len(raw[split][0]), nmax, 4), -1.0, dtype=np.float32)
        for i, a in enumerate(raw[split][0]):
            arr[i, :a.shape[0]] = a
        np.save(d / f"{split}.npy", arr)
        np.save(d / f"{split}_labels.npy", np.asarray(raw[split][1], dtype=np.int64))
        last_shape = arr.shape

    print(f"已生成 {root}")
    print(f"  frames/train {args.train} 个、frames/test {args.test} 个 .npz（(T,2,H,W) 帧栈）")
    print(f"  raw/train.npy {last_shape}（(N,M,4) 原始事件）+ labels.npy")
    print("\n跑通 npy 链路：")
    print("  python -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_npy.yaml")


if __name__ == "__main__":
    main()
