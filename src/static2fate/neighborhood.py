"""An optional residual correction to the pretrained video U-Net's second encoder stage."""

import torch
from torch import nn
from torch.nn import functional as F


def adjacent_distance(offsets, motion=None):
    """Squared spatial distance to the chosen center in previous/following frame order."""
    dy, dx = torch.meshgrid(offsets, offsets, indexing="ij")
    if motion is None:
        return (dy.square() + dx.square()).flatten().repeat(2)[None, None, :, None, None]
    grid = torch.stack([dy.flatten(), dx.flatten()], dim=1)[None, :, :, None, None]
    forward = motion[:, None]
    previous_cost = (grid + forward).square().sum(dim=2)
    following_cost = (grid - forward).square().sum(dim=2)
    return torch.cat([previous_cost, following_cost], dim=1).unsqueeze(1)


class NeighborAttention(nn.Module):
    """Attend to valid positions in the preceding and following feature maps."""

    def __init__(self, channels, radius, width=16):
        super().__init__()
        if radius not in (0, 1):
            raise ValueError("use radius zero (matched control) or one")
        self.radius = radius
        self.qkv = nn.Conv2d(channels, 3 * width, 1)
        self.out = nn.Conv2d(width, channels, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.distance_penalty = nn.Parameter(torch.tensor(0.5))

    def forward(self, h, frames, motion=None):
        if frames == 1:
            return h
        bt, _, height, width = h.shape
        b = bt // frames
        q, k, v = self.qkv(h).chunk(3, dim=1)
        depth = q.shape[1]
        radius = self.radius
        window = 2 * radius + 1
        offsets = torch.arange(-radius, radius + 1, device=h.device)
        if motion is not None and motion.shape != (b, 2, height, width):
            raise ValueError("expected one row/column displacement per sample and spatial site")
        distance = adjacent_distance(offsets, motion)
        q = q.reshape(b, frames, depth, 1, height, width)

        def adjacent(x):
            patches = F.unfold(x, window, padding=radius).reshape(b, frames, depth, -1, height, width)
            empty = torch.zeros_like(patches[:, :1])
            return torch.cat([torch.cat([empty, patches[:, :-1]], 1), torch.cat([patches[:, 1:], empty], 1)], 3)

        keys = adjacent(k)
        values = adjacent(v)
        spatial = F.unfold(h.new_ones(1, 1, height, width), window, padding=radius).reshape(1, -1, height, width)
        f = torch.arange(frames, device=h.device)[:, None, None, None]
        valid = torch.cat([(f > 0) & spatial.bool(), (f < frames - 1) & spatial.bool()], 1)
        logits = (q * keys).sum(2) * depth**-0.5 - F.softplus(self.distance_penalty) * distance
        weights = logits.masked_fill(~valid, -torch.inf).softmax(2)
        out = (weights.unsqueeze(2) * values).sum(3).reshape(bt, depth, height, width)
        return h + self.out(out)
