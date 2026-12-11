"""TSMixer-style multivariate forecaster for 9FBG spectra and wrench data.

Adapted from TSMixer in Time-Series-Library (MIT License).
Copyright (c) 2021 THUML @ Tsinghua University.
"""
from __future__ import annotations

from torch import nn

from .timexer_labels import POINT_CLASS_COUNT


class _MixerBlock(nn.Module):
    def __init__(self, context: int, channels: int, width: int, dropout: float):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Linear(context, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, context), nn.Dropout(dropout),
        )
        self.channel = nn.Sequential(
            nn.Linear(channels, width), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(width, channels), nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.temporal(x.transpose(1, 2)).transpose(1, 2)
        return x + self.channel(x)


class TSMixerWrench(nn.Module):
    """Inputs [batch, context, 518]; outputs future wrench and point logits."""
    def __init__(self, config: dict):
        super().__init__()
        self.context = config["context_length"]
        self.horizon = config["prediction_length"]
        channels = 518
        width = config["mixer_dim"]
        dropout = config["dropout"]
        self.blocks = nn.ModuleList([
            _MixerBlock(self.context, channels, width, dropout)
            for _ in range(config["mixer_layers"])
        ])
        self.temporal_projection = nn.Linear(self.context, self.horizon)
        self.wrench_projection = nn.Linear(channels, 6)
        self.point_head = nn.Linear(channels, POINT_CLASS_COUNT) if config.get("position_head", False) else None

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (self.context, 518):
            raise ValueError(f"TSMixer 输入必须为 [批次,{self.context},518]")
        hidden = x
        for block in self.blocks:
            hidden = block(hidden)
        future = self.temporal_projection(hidden.transpose(1, 2)).transpose(1, 2)
        wrench = self.wrench_projection(future)
        if self.point_head is None:
            return wrench
        return wrench, self.point_head(hidden[:, -1])


def build_network(config: dict) -> TSMixerWrench:
    return TSMixerWrench(config)
