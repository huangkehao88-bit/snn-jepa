"""JEPA 封装：online encoder / EMA target / predictor + SIGReg。

设计要点（P1 要在此文件上继续做）：
- 掩码是「空间块掩码 + 时间外推」的雏形，时间外推还没实现，见 TODO。
- 目标编码器也是脉冲网络，EMA 在脉冲域做，比 ANN teacher 更省但更难稳。
- 发放率正则 rate_weight 是脉冲域特有的防坍缩手段，论文里值得单独消融。
"""
from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ..data.tokenizer import PatchTokenizer, VoxelTokenizer
from ..eval.ops import active_counter
from .dense_vit import DenseViT
from .spike_vit import SpikeViT


def build_encoder(cfg: dict) -> nn.Module:
    """model.kind=snn（默认）| ann。ann 是论文主表的稠密对照臂，同深同宽。"""
    m = cfg["model"]
    common = dict(
        dim=m["dim"],
        depth=m["depth"],
        heads=m["heads"],
        mlp_ratio=m["mlp_ratio"],
        steps=m.get("steps", 2),
    )
    if m.get("kind", "snn") == "ann":
        return DenseViT(**common)
    return SpikeViT(tau=m["tau"], threshold=m["threshold"], **common)


def build_tokenizer(cfg: dict, dim: int) -> nn.Module:
    kind = cfg["model"].get("tokenizer", "patch")
    common = dict(
        height=cfg["data"]["height"],
        width=cfg["data"]["width"],
        bins=cfg["data"]["bins"],
        patch=cfg["data"]["patch"],
        dim=dim,
    )
    if kind == "voxel":
        return VoxelTokenizer(**common)
    return PatchTokenizer(**common, max_tokens=cfg["data"].get("max_tokens", 64))


def sigreg(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """方差-协方差正则：防止表征坍缩（VICReg 的简化版）。"""
    b, l, d = z.shape
    z = z.reshape(b * l, d)
    z = z - z.mean(dim=0, keepdim=True)
    std = torch.sqrt(z.var(dim=0) + eps)
    loss_var = torch.relu(1.0 - std).mean()
    cov = (z.T @ z) / max(z.shape[0] - 1, 1)
    off = cov - torch.diag_embed(torch.diagonal(cov))
    return loss_var + off.pow(2).mean()


class Predictor(nn.Module):
    def __init__(self, dim: int, depth: int = 2, heads: int = 4):
        super().__init__()
        self.pos = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=heads, dim_feedforward=dim * 2,
            batch_first=True, norm_first=True, dropout=0.0, activation="gelu")
        self.blocks = nn.TransformerEncoder(layer, num_layers=depth)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ctx_tokens, ctx_coords, tgt_coords, n_ctx: int):
        ctx = ctx_tokens + self.pos(ctx_coords)
        query = self.mask_token.expand(tgt_coords.shape[0], tgt_coords.shape[1], -1)
        query = query + self.pos(tgt_coords)
        seq = torch.cat([ctx, query], dim=1)
        out = self.norm(self.blocks(seq))
        return out[:, n_ctx:]


class JEPA(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        dim = cfg["model"]["dim"]
        self.tokenizer = build_tokenizer(cfg, dim)
        self.encoder = build_encoder(cfg)
        self.target_encoder = copy.deepcopy(self.encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad_(False)
        self.predictor = Predictor(dim, depth=2, heads=cfg["model"]["heads"])
        self.mask_ratio = cfg["jepa"]["mask_ratio"]

    def _encode(self, tokens, valid):
        return self.encoder(tokens, valid)

    @torch.no_grad()
    def _encode_target(self, tokens, valid):
        return self.target_encoder(tokens, valid)

    def forward(self, events: torch.Tensor, mask: torch.Tensor):
        tokens, coords, valid = self.tokenizer(events, mask)
        b, l, _ = tokens.shape

        z_online = self._encode(tokens, valid)
        # 目标编码器不计入推理能耗（它只在训练时存在）
        with active_counter(None):
            z_target = self._encode_target(tokens, valid)

        n_vis = max(1, int(round(l * (1.0 - self.mask_ratio))))
        perm = torch.randperm(l, device=tokens.device)
        vis_idx, msk_idx = perm[:n_vis], perm[n_vis:]

        pred = self.predictor(
            z_online[:, vis_idx], coords[:, vis_idx], coords[:, msk_idx], n_vis)

        target = z_target[:, msk_idx].detach()
        loss_pred = nn.functional.smooth_l1_loss(
            pred, target, beta=self.cfg["jepa"]["smooth_l1_beta"])
        loss_reg = sigreg(z_target[:, msk_idx])
        # 用张量而不是 float：v1 里 rate 是 .item() 出来的常数，
        # rate_weight 那一项对梯度没有任何贡献，等于没开这个正则。
        rate = self.encoder.rate_tensor

        total = (loss_pred
                 + self.cfg["jepa"]["sigreg_weight"] * loss_reg
                 + self.cfg["jepa"]["rate_weight"] * rate)
        return {
            "loss": total,
            "loss_pred": loss_pred.detach(),
            "loss_sigreg": loss_reg.detach(),
            "spike_rate": rate.detach(),
        }

    @torch.no_grad()
    def update_target(self, momentum: float) -> None:
        for ps, pt in zip(self.encoder.parameters(), self.target_encoder.parameters()):
            pt.data.mul_(momentum).add_(ps.data, alpha=1.0 - momentum)

    @torch.no_grad()
    def embed(self, events: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        tokens, _, valid = self.tokenizer(events, mask)
        z = self._encode(tokens, valid)
        w = valid.float().unsqueeze(-1)
        return (z * w).sum(1) / w.sum(1).clamp_min(1e-6)