"""事件 → token。两种实现，用于论文里的 A/B：

1. PatchTokenizer：稀疏异步 patch token（P1 主张的表示，保留空间稀疏性）
2. VoxelTokenizer：体素化再 patchify（传统做法，作为对照组）
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchTokenizer(nn.Module):
    """每个 patch 聚合「分箱极性计数 + 质心」，只保留活跃 patch。

    输出：
      tokens: (B, L, dim)
      coords: (B, L, 2)  patch 中心，归一化到 [-1, 1]
      valid:  (B, L)     该 token 是否真的收到过事件
    """

    def __init__(self, height: int = 48, width: int = 48, bins: int = 6,
                 patch: int = 8, dim: int = 96, max_tokens: int = 64):
        super().__init__()
        assert height % patch == 0 and width % patch == 0, "H/W 必须能被 patch 整除"
        self.h, self.w = height, width
        self.bins, self.patch, self.dim = bins, patch, dim
        self.nx, self.ny = width // patch, height // patch
        self.n_patch = self.nx * self.ny
        self.max_tokens = min(max_tokens, self.n_patch)

        feat_dim = 2 * bins + 2  # 极性×时间箱 的计数 + 质心 (cx, cy)
        self.proj = nn.Linear(feat_dim, dim)
        # patch 位置编码（可学习，替代三角编码，便于小数据）
        self.pos = nn.Parameter(torch.zeros(1, self.n_patch, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, events: torch.Tensor, mask: torch.Tensor):
        b, _, _ = events.shape
        device = events.device
        t, x, y, p = (events[..., i] for i in range(4))

        px = (x / self.patch).floor().clamp(0, self.nx - 1)
        py = (y / self.patch).floor().clamp(0, self.ny - 1)
        patch_idx = (py * self.nx + px).long()
        bin_idx = (t.clamp(0, 0.999) * self.bins).floor().long()
        pol = (p > 0).long()

        flat = (patch_idx * self.bins + bin_idx) * 2 + pol  # (B, N)
        flat = flat.masked_fill(~mask, -1).clamp_min(0)
        ones = mask.float()

        counts = torch.zeros(b, self.n_patch * self.bins * 2, device=device)
        counts.scatter_add_(1, flat, ones)
        counts = counts.view(b, self.n_patch, self.bins, 2).permute(0, 1, 3, 2)
        rate = counts.reshape(b, self.n_patch, -1) / (self.patch * self.patch)

        cnt = torch.zeros(b, self.n_patch, device=device)
        cnt.scatter_add_(1, patch_idx, ones)
        sx = torch.zeros(b, self.n_patch, device=device)
        sx.scatter_add_(1, patch_idx, x)
        sy = torch.zeros(b, self.n_patch, device=device)
        sy.scatter_add_(1, patch_idx, y)
        cx = (sx / cnt.clamp_min(1)) / self.w * 2 - 1
        cy = (sy / cnt.clamp_min(1)) / self.h * 2 - 1

        feats = torch.cat([rate, cx.unsqueeze(-1), cy.unsqueeze(-1)], dim=-1)

        activity = cnt
        k = self.max_tokens
        topk = activity.topk(k, dim=1)
        idx = topk.indices                      # (B, k) 选中的 patch
        gather_idx = idx.unsqueeze(-1).expand(-1, -1, feats.shape[-1])
        sel_feats = feats.gather(1, gather_idx)
        pos = self.pos.expand(b, -1, -1)
        tokens = self.proj(sel_feats) + pos.gather(
            1, idx.unsqueeze(-1).expand(-1, -1, self.dim))

        # patch 中心坐标，作为 JEPA predictor 的位置条件
        px_c = (idx % self.nx).float() + 0.5
        py_c = torch.div(idx, self.nx, rounding_mode="floor").float() + 0.5
        coords = torch.stack([
            px_c / self.nx * 2 - 1,
            py_c / self.ny * 2 - 1,
        ], dim=-1)

        valid = activity.gather(1, idx) > 0
        return tokens, coords, valid

    def token_macs(self) -> int:
        return self.proj.in_features * self.proj.out_features


class VoxelTokenizer(nn.Module):
    """体素化基线：把事件堆成 (B, T, 2, H, W)，再 patchify 后线性投影。"""

    def __init__(self, height: int = 48, width: int = 48, bins: int = 6,
                 patch: int = 8, dim: int = 96):
        super().__init__()
        self.h, self.w, self.bins, self.patch = height, width, bins, patch
        self.nx, self.ny = width // patch, height // patch
        self.n_patch = self.nx * self.ny
        feat_dim = bins * 2 * patch * patch
        self.proj = nn.Linear(feat_dim, dim)
        self.pos = nn.Parameter(torch.zeros(1, self.n_patch, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, events: torch.Tensor, mask: torch.Tensor):
        b, _, _ = events.shape
        device = events.device
        t, x, y, p = (events[..., i] for i in range(4))
        xi = x.long().clamp(0, self.w - 1)
        yi = y.long().clamp(0, self.h - 1)
        bi = (t.clamp(0, 0.999) * self.bins).floor().long()
        pi = (p > 0).long()

        flat = ((bi * 2 + pi) * self.h + yi) * self.w + xi
        flat = flat.masked_fill(~mask, 0)
        vox = torch.zeros(b, self.bins * 2 * self.h * self.w, device=device)
        vox.scatter_add_(1, flat, mask.float())
        vox = vox.view(b, self.bins * 2, self.h, self.w)

        patches = F.unfold(vox, kernel_size=self.patch, stride=self.patch)
        patches = patches.transpose(1, 2)  # (B, L, C*p*p)
        tokens = self.proj(patches) + self.pos

        grid_x = torch.arange(self.nx, device=device).float() + 0.5
        grid_y = torch.arange(self.ny, device=device).float() + 0.5
        gy, gx = torch.meshgrid(grid_y, grid_x, indexing="ij")
        coords = torch.stack([gx.reshape(-1) / self.nx * 2 - 1,
                              gy.reshape(-1) / self.ny * 2 - 1], dim=-1)
        coords = coords.unsqueeze(0).expand(b, -1, -1)
        valid = torch.ones(b, self.n_patch, dtype=torch.bool, device=device)
        return tokens, coords, valid