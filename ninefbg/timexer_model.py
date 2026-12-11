"""9FBG TimeXer-style multivariate wrench forecaster.

Adapted from TimeXer in Time-Series-Library (MIT License).
Copyright (c) 2021 THUML @ Tsinghua University.
This adaptation keeps the patch/global-token and endogenous/exogenous cross-attention
pattern while removing unrelated TSLib runtime dependencies and calendar marks.
"""
from __future__ import annotations

import torch
from torch import nn

from .timexer_labels import POINT_CLASS_COUNT, NO_CONTACT_CLASS, POINT_LABELS, decode_point_logits


class _Block(nn.Module):
    def __init__(self, width: int, heads: int, ff: int, dropout: float):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.norm3 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, ff), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(ff, width), nn.Dropout(dropout))
        self.dropout = nn.Dropout(dropout)

    def forward(self, patches, globals_, exogenous):
        b, variables, tokens, width = patches.shape
        flat = patches.reshape(b * variables, tokens, width)
        attended = self.self_attn(flat, flat, flat, need_weights=False)[0]
        flat = self.norm1(flat + self.dropout(attended))
        local, global_token = flat[:, :-1], flat[:, -1:]
        context = exogenous[:, None].expand(b, variables, -1, -1).reshape(b * variables, exogenous.shape[1], width)
        global_token = self.norm2(global_token + self.dropout(self.cross_attn(global_token, context, context, need_weights=False)[0]))
        merged = torch.cat((local, global_token), dim=1)
        merged = self.norm3(merged + self.ff(merged))
        return merged.reshape(b, variables, tokens, width)


class TimeXerWrench(nn.Module):
    """Inputs [batch, context, 518]; outputs wrench forecast and optional point logits."""
    def __init__(self, config: dict):
        super().__init__()
        self.context = config["context_length"]
        self.horizon = config["prediction_length"]
        self.patch = config["patch_length"]
        width = config["model_dim"]
        heads = config["attention_heads"]
        if width % heads:
            raise ValueError("TimeXer 模型维度必须能被注意力头数整除")
        if self.context % self.patch:
            raise ValueError("TimeXer 历史窗口长度必须能被分块长度整除")
        self.spectrum_projection = nn.Linear(512, width)
        self.patch_projection = nn.Linear(self.patch, width, bias=False)
        self.position = nn.Parameter(torch.randn(1, self.context // self.patch + 1, width) * .02)
        self.global_tokens = nn.Parameter(torch.randn(1, 6, 1, width) * .02)
        self.blocks = nn.ModuleList([_Block(width, heads, config["feed_forward_dim"], config["dropout"])
                                     for _ in range(config["encoder_layers"])])
        self.norm = nn.LayerNorm(width)
        self.point_classes = 26 if config.get("position_head", False) else 0
        self.head = nn.Sequential(nn.Flatten(start_dim=2),
                                  nn.Linear(width * (self.context // self.patch + 1), self.horizon))
        self.point_head = (nn.Linear(6 * width * (self.context // self.patch + 1), self.point_classes)
                           if self.point_classes else None)
        self.dropout = nn.Dropout(config["dropout"])

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.context, 518):
            raise ValueError(f"TimeXer 输入必须为 [批次,{self.context},518]")
        spectrum, wrench = x[..., :512], x[..., 512:]
        # Each of the six wrench axes is an endogenous variable with patched history;
        # the 512 calibrated spectral channels are exogenous context variables.
        patches = wrench.transpose(1, 2).unfold(-1, self.patch, self.patch)
        patches = self.patch_projection(patches) + self.position[:, :patches.shape[-2]]
        global_tokens = self.global_tokens.expand(x.shape[0], -1, -1, -1)
        hidden = self.dropout(torch.cat((patches, global_tokens), dim=2))
        hidden = hidden + self.position[:, -1:, :].unsqueeze(1)
        exogenous = self.spectrum_projection(spectrum)
        for block in self.blocks:
            hidden = block(hidden, global_tokens, exogenous)
        hidden = self.norm(hidden)
        # [B, axes, horizon] -> [B, horizon, axes]
        wrench = self.head(hidden).transpose(1, 2)
        if self.point_head is None:
            return wrench
        point_logits = self.point_head(hidden.flatten(start_dim=1))
        return wrench, point_logits


def build_network(config: dict) -> TimeXerWrench:
    return TimeXerWrench(config)
