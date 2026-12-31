"""精度–成本敏感性协议：扫 T（脉冲时间步）× u_th（发放阈值）。

这就是 Deng et al. 2020 Fig. 13 的做法，也是我们三篇论文「能耗表」的统一出处：
同一份权重，只改推理预算，画出「精度 vs 计算量」前沿，而不是报一个点。

用法：
    python -m snn_jepa.eval.protocol --config configs/eval_protocol.yaml
    python -m snn_jepa.eval.protocol --config configs/eval_protocol.yaml --set steps="[1,2,8]"

输出：
    <out_dir>/protocol.csv    每个 (T, u_th) 一行，可直接进论文表
    <out_dir>/protocol.json   同上，结构化
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from ..data.events import SyntheticEventDataset, collate_events
from ..models.jepa import JEPA
from ..utils.config import load_config
from ..utils.seed import resolve_device, set_seed
from .energy import measure_ops
from .ops import OpCounter


def _loaders(cfg: dict, n_train: int = 320, n_test: int = 128):
    d = cfg["data"]
    if d["source"] != "synthetic":
        raise NotImplementedError("协议脚本目前只挂合成数据；真实数据集接口在 data/events.py")
    mk = lambda n, s: DataLoader(
        SyntheticEventDataset(n, d["num_classes"], d["height"], d["width"], seed=s),
        batch_size=d["batch_size"], num_workers=0, collate_fn=collate_events)
    return mk(n_train, 1), mk(n_test, 2)


@torch.no_grad()
def _extract(model: JEPA, loader: DataLoader, device, max_batches: int = 8):
    feats, labels = [], []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        ev, mask = batch["events"].to(device), batch["mask"].to(device)
        feats.append(model.embed(ev, mask).cpu())
        labels.append(batch["label"])
    return torch.cat(feats), torch.cat(labels)


def _train_head(x: torch.Tensor, y: torch.Tensor, n_cls: int, device,
                iters: int = 200, lr: float = 1e-2) -> nn.Linear:
    head = nn.Linear(x.shape[1], n_cls).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.0)
    x, y = x.to(device), y.to(device)
    for _ in range(iters):
        loss = nn.functional.cross_entropy(head(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return head.eval()


def _variant(base_cfg: dict, steps: int, threshold: float) -> dict:
    cfg = copy.deepcopy(base_cfg)
    cfg["model"]["steps"] = int(steps)
    cfg["model"]["threshold"] = float(threshold)
    return cfg


def run(spec: dict) -> list[dict]:
    model_cfg = load_config(["x", "--config", spec["base_config"]])
    set_seed(model_cfg["seed"])
    device = resolve_device(model_cfg.get("device", "auto"))

    ckpt = Path(spec["ckpt"])
    if not ckpt.exists():
        raise FileNotFoundError(f"先跑预训练：{ckpt}")
    state = torch.load(ckpt, map_location=device, weights_only=False)["model"]

    n_cls = model_cfg["data"]["num_classes"]
    tr_loader, te_loader = _loaders(model_cfg)

    ec = spec.get("energy", {})
    mk_counter = lambda: OpCounter(e_mul_pj=ec.get("e_mul_pj", 3.7),
                                   e_add_pj=ec.get("e_add_pj", 0.9),
                                   w_bits=ec.get("w_bits", 32),
                                   s_bits=ec.get("s_bits", 1))

    # 1) 在基准预算下训一次线性头，之后所有变体共用（冻结编码器，只改推理预算）
    b_steps = spec.get("baseline", {}).get("steps", 2)
    b_thr = spec.get("baseline", {}).get("threshold", 1.0)
    base_model = JEPA(_variant(model_cfg, b_steps, b_thr)).to(device)
    base_model.load_state_dict(state)
    base_model.eval()
    x_tr, y_tr = _extract(base_model, tr_loader, device)
    head = _train_head(x_tr, y_tr, n_cls, device)

    rows: list[dict] = []
    for steps in spec["steps"]:
        for thr in spec["thresholds"]:
            cfg = _variant(model_cfg, steps, thr)
            model = JEPA(cfg).to(device)
            model.load_state_dict(state)
            model.eval()

            batch = next(iter(te_loader))
            ev, mask = batch["events"].to(device), batch["mask"].to(device)
            eff = measure_ops(model, ev, mask, counter=mk_counter())

            x_te, y_te = _extract(model, te_loader, device)
            with torch.no_grad():
                acc = (head(x_te.to(device)).argmax(-1) == y_te.to(device)).float().mean().item()

            rows.append({"steps": int(steps), "threshold": float(thr),
                         "acc": round(acc, 4), **eff})
            print(f"T={steps:d} u_th={thr:.2f} | acc={acc:.4f} "
                  f"add={eff['add_g']:.4f}G mul={eff['mul_g']:.4f}G "
                  f"E={eff['energy_mj_45nm']:.4f}mJ ratio={eff['energy_ratio_vs_ann']:.2f}",
                  flush=True)
    return rows


def save(rows: list[dict], out_dir: str | Path) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "protocol.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "protocol.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/eval_protocol.yaml")
    parser.add_argument("--set", action="append", default=[], help="a.b=c 形式覆盖")
    args, _ = parser.parse_known_args()

    spec = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
    for item in args.set:
        if "=" not in item:
            continue
        k, v = item.split("=", 1)
        spec[k.strip()] = yaml.safe_load(v.strip())

    rows = run(spec)
    save(rows, spec.get("out_dir", "runs/protocol"))
    print(f"结果已写入 {spec.get('out_dir', 'runs/protocol')}/protocol.csv")


if __name__ == "__main__":
    main()
