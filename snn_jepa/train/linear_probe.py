"""线性探测：冻结编码器，只训一个线性头。

论文里这张表是最关键的证据——「1% 标注下比从头训高多少」，
所以务必用同一套划分、同一组种子跑随机初始化 baseline。
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.events import build_dataset, collate_events
from ..models.jepa import JEPA
from ..utils.config import load_config
from ..utils.logging import Logger
from ..utils.seed import resolve_device, set_seed


@torch.no_grad()
def extract(model: JEPA, loader: DataLoader, device, max_batches: int = 20):
    feats, labels = [], []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        ev, mask = batch["events"].to(device), batch["mask"].to(device)
        feats.append(model.embed(ev, mask).cpu())
        labels.append(batch["label"])
    return torch.cat(feats), torch.cat(labels)


def main(cfg: dict | None = None) -> float:
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "auto"))
    logger = Logger(Path(cfg["train"]["out_dir"]) / "linear_probe")

    ckpt_path = Path(cfg["train"]["out_dir"]) / "last.ckpt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"先跑预训练：{ckpt_path}")

    model = JEPA(cfg).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=False)["model"]
    model.load_state_dict(state)
    model.eval()

    d = cfg["data"]
    # 合成数据沿用固定样本数，保证历史数字可比；真实数据由磁盘 split 决定
    mk = lambda split, n, seed: DataLoader(
        build_dataset(cfg, split, n=n, seed=seed),
        batch_size=d["batch_size"], num_workers=0, collate_fn=collate_events)
    train_loader, test_loader = mk("train", 320, 1), mk("test", 128, 2)

    x_tr, y_tr = extract(model, train_loader, device)
    x_te, y_te = extract(model, test_loader, device)

    head = nn.Linear(x_tr.shape[1], d["num_classes"]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=1e-2, weight_decay=0.0)
    for _ in range(200):
        logits = head(x_tr.to(device))
        loss = nn.functional.cross_entropy(logits, y_tr.to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        acc = (head(x_te.to(device)).argmax(-1) == y_te.to(device)).float().mean().item()

    logger.summary(linear_probe_acc=round(acc, 4), n_train=len(y_tr), n_test=len(y_te))
    return acc


if __name__ == "__main__":
    main()