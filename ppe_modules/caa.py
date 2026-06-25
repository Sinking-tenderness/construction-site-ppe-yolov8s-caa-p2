from __future__ import annotations

import torch
from torch import nn
from ultralytics.nn.modules.block import C2f


class ContextAnchorAttention(nn.Module):
    """Lightweight CAA block adapted from PKINet (CVPR 2024).

    The block aggregates local context with average pooling and captures
    long-range horizontal/vertical context using depthwise strip convolutions.
    Input and output shapes are identical.
    """

    def __init__(self, channels: int, kernel_size: int = 11) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")

        padding = kernel_size // 2
        self.avg_pool = nn.AvgPool2d(kernel_size=7, stride=1, padding=3)
        self.pre = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(),
        )
        self.h_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=(1, kernel_size),
            padding=(0, padding),
            groups=channels,
            bias=False,
        )
        self.v_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=(kernel_size, 1),
            padding=(padding, 0),
            groups=channels,
            bias=False,
        )
        self.post = nn.Sequential(
            nn.Conv2d(channels, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
        )
        self.gate = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attention = self.avg_pool(x)
        attention = self.pre(attention)
        attention = self.h_conv(attention)
        attention = self.v_conv(attention)
        attention = self.gate(self.post(attention))
        return x * attention


class C2fCAA(C2f):
    """Drop-in C2f replacement followed by Context Anchor Attention.

    Explicit c1/c2 arguments let Ultralytics parse this custom YAML module
    without patching its internal parse_model implementation.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        shortcut: bool = False,
        kernel_size: int = 11,
        g: int = 1,
        e: float = 0.5,
    ) -> None:
        super().__init__(c1, c2, n=n, shortcut=shortcut, g=g, e=e)
        self.caa = ContextAnchorAttention(c2, kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.caa(super().forward(x))

    def forward_split(self, x: torch.Tensor) -> torch.Tensor:
        return self.caa(super().forward_split(x))

