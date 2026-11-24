"""Classical controls sharing the PQC's 6-dimensional input."""

from __future__ import annotations

import torch
from torch import nn


class SameInputMLP(nn.Module):
    """MLP on the same 6 features as PQC, with empty-set anchoring."""

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(6, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor, empty: torch.Tensor) -> torch.Tensor:
        if x.shape != empty.shape:
            raise ValueError("empty must have the same shape as x")
        return self.net(x).squeeze(-1) - self.net(empty).squeeze(-1)
