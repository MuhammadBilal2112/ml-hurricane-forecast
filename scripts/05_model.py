"""HurricaneMLP — regression MLP for 7-day-ahead hurricane forecasting.

Default architecture (v2):
    Linear(36 -> 256) -> ReLU -> Dropout(0.3)
    Linear(256 -> 128) -> ReLU -> Dropout(0.3)
    Linear(128 -> 64)  -> ReLU -> Dropout(0.3)
    Linear(64  -> 32)  -> ReLU                 (no dropout on last hidden)
    Linear(32  -> 5)                           (linear regression head)

Pass hidden_dims=(128, 64, 32), dropout=0.2 to recover the v1 architecture
(needed when loading model_v1_baseline.pt).
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn


class HurricaneMLP(nn.Module):
    def __init__(
        self,
        input_dim: int = 36,
        output_dim: int = 5,
        hidden_dims: Sequence[int] = (256, 128, 64, 32),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dims = tuple(hidden_dims)
        self.dropout_p = float(dropout)

        layers: list[nn.Module] = []
        prev = self.input_dim
        n_hidden = len(self.hidden_dims)
        for i, h in enumerate(self.hidden_dims):
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU(inplace=False))
            # Dropout on every hidden layer EXCEPT the last hidden one.
            if i < n_hidden - 1:
                layers.append(nn.Dropout(self.dropout_p))
            prev = h
        layers.append(nn.Linear(prev, self.output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def __repr__(self) -> str:
        n_params = sum(p.numel() for p in self.parameters())
        n_train  = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return (
            f"HurricaneMLP(input_dim={self.input_dim}, "
            f"output_dim={self.output_dim}, "
            f"hidden_dims={self.hidden_dims}, "
            f"dropout={self.dropout_p}, "
            f"params={n_params:,}, trainable={n_train:,})\n{self.net}"
        )
