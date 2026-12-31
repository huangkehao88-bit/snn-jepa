"""JEPA 预训练入口。

用法：
    python -m snn_jepa.train.pretrain_jepa --config configs/p1_jepa_toy.yaml
    python -m snn_jepa.train.pretrain_jepa --config configs/base.yaml --set data.batch_size=32
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from ..data.events import SyntheticEventDataset, collate_events
from ..eval.energy import measure_ops
from ..models.jepa import JEPA
from ..utils.config import load_config
from ..utils.logging import Logger
from ..utils.seed import resolve_device, set_seed


def build_loader(cfg: dict) -> DataLoader:
    d = cfg["data"]
    if d["source"] != "synthetic":
        raise NotImplementedError(
            "先在 data/events.py 里接 npy/h5 数据集，再把 data.source 改成对应值")
    n = d["batch_size"] * cfg["train"]["steps_per_epoch"] * cfg["train"]["epochs"] + 64
    ds = SyntheticEventDataset(
        num_samples=n,
        num_classes=d["num_classes"],
        height=d["height"],
        width=d["width"],
        seed=cfg["seed"],
    )
    return DataLoader(ds, batch_size=d["batch_size"], shuffle=True,
                      num_workers=d["num_workers"], collate_fn=collate_events,
                      drop_last=True)


def lr_lambda(step: int, warmup: int, total: int) -> float:
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def main(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    set_seed(cfg["seed"])
    device = resolve_device(cfg.get("device", "auto"))
    logger = Logger(cfg["train"]["out_dir"])
    logger.info(f"device={device} config={cfg['data']['source']}")

    loader = build_loader(cfg)
    model = JEPA(cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"trainable params: {n_params / 1e6:.3f}M")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    total = cfg["train"]["epochs"] * cfg["train"]["steps_per_epoch"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, cfg["train"]["warmup"], total))

    step = 0
    t0 = time.time()
    for _epoch in range(cfg["train"]["epochs"]):
        for batch in loader:
            ev = batch["events"].to(device)
            mask = batch["mask"].to(device)

            out = model(ev, mask)
            opt.zero_grad(set_to_none=True)
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["train"]["grad_clip"])
            opt.step()
            sched.step()
            model.update_target(cfg["jepa"]["ema"])

            if step % cfg["train"]["log_every"] == 0:
                logger.log(step,
                           loss=out["loss"].item(),
                           pred=out["loss_pred"].item(),
                           sigreg=out["loss_sigreg"].item(),
                           rate=out["spike_rate"].item(),
                           lr=sched.get_last_lr()[0])
            step += 1
            if step >= total:
                break

    out_dir = Path(cfg["train"]["out_dir"])
    torch.save({"model": model.state_dict(), "cfg": cfg}, out_dir / "last.ckpt")

    eff = measure_ops(model, ev, mask)
    logger.summary(steps=step, seconds=round(time.time() - t0, 1), **eff)
    return {"steps": step, **eff}


if __name__ == "__main__":
    main()