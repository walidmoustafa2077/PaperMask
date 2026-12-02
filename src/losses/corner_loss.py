"""Target encoding and penalty-reduced focal + masked L1 offset loss."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils.size import size_wh


def encode_targets(corners_px: torch.Tensor, img_size: int | tuple,
                   heatmap_size: int | tuple,
                   sigma: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, n, _ = corners_px.shape
    device = corners_px.device
    img_w, img_h = size_wh(img_size)
    hm_w, hm_h = size_wh(heatmap_size)
    stride_x = img_w / hm_w
    stride_y = img_h / hm_h

    hm_coord = corners_px / torch.tensor(
        [stride_x, stride_y], device=device, dtype=corners_px.dtype)
    # The Gaussian is centred on the exact sub-pixel position, so the decoded argmax is the
    # nearest cell, with ties (frac == 0.5) resolved downwards exactly like torch.max's
    # first-index rule. Offsets are stored on that cell, which keeps decode exact:
    #   (cell + offset) * stride == corner
    base = torch.floor(hm_coord)
    frac = hm_coord - base
    cells = torch.where(frac > 0.5, base + 1.0, base)
    cells[..., 0] = cells[..., 0].clamp(0, hm_w - 1)
    cells[..., 1] = cells[..., 1].clamp(0, hm_h - 1)
    cells = cells.long()
    offsets = hm_coord - cells.to(hm_coord.dtype)

    ys = torch.arange(hm_h, device=device, dtype=torch.float32).view(1, 1, -1, 1)
    xs = torch.arange(hm_w, device=device, dtype=torch.float32).view(1, 1, 1, -1)

    dx = xs - hm_coord[..., 0].view(b, n, 1, 1)
    dy = ys - hm_coord[..., 1].view(b, n, 1, 1)
    hm = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma * sigma))

    mask = torch.zeros(b, n, hm_h, hm_w, device=device)
    off = torch.zeros(b, 2 * n, hm_h, hm_w, device=device)

    bi = torch.arange(b, device=device).view(b, 1).expand(b, n)
    ci = torch.arange(n, device=device).view(1, n).expand(b, n)
    mask[bi, ci, cells[..., 1], cells[..., 0]] = 1.0
    off[bi, 2 * ci, cells[..., 1], cells[..., 0]] = offsets[..., 0]
    off[bi, 2 * ci + 1, cells[..., 1], cells[..., 0]] = offsets[..., 1]
    return hm, off, mask


class CornerLoss(nn.Module):
    def __init__(self, heatmap_weight: float = 1.0, offset_weight: float = 1.0,
                 sigma: float = 2.0):
        super().__init__()
        self.heatmap_weight = heatmap_weight
        self.offset_weight = offset_weight
        self.sigma = sigma

    def forward(self, logits: torch.Tensor, offsets: torch.Tensor,
                corners_px: torch.Tensor, img_size: int | tuple,
                heatmap_size: int | tuple) -> dict[str, torch.Tensor]:
        b = logits.shape[0]
        target, off_t, mask = encode_targets(corners_px, img_size, heatmap_size, self.sigma)

        # Focal terms are evaluated in float32: under autocast, sigmoid(logits) saturates to
        # exactly 1.0 in fp16 (1 - 1e-4 rounds up to 1.0), so -log(1 - p) becomes inf and
        # inf * 0 (the masked-out peak cell) turns the whole loss into NaN.
        p = torch.sigmoid(logits.float()).clamp(1e-4, 1 - 1e-4)
        # CenterNet penalty-reduced focal loss. The positive term is applied only to the peak
        # cell (where the offset is regressed); the negative term is Gaussian-weighted so the
        # ring around the peak is pressed towards zero without dominating the gradient.
        pos_loss = -torch.log(p) * (1 - p).pow(2) * mask
        neg_loss = -torch.log(1 - p) * p.pow(2) * (1.0 - target).pow(4) * (1.0 - mask)
        n = b * logits.shape[1]
        heatmap_loss = (pos_loss.sum() + neg_loss.sum()) / n

        offset_loss = F.l1_loss(offsets.float() * mask.repeat_interleave(2, dim=1),
                                off_t * mask.repeat_interleave(2, dim=1), reduction="sum") / n

        total = self.heatmap_weight * heatmap_loss + self.offset_weight * offset_loss
        return {"total": total, "heatmap": heatmap_loss.detach(),
                "offset": offset_loss.detach()}
