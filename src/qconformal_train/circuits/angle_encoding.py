from __future__ import annotations

from typing import cast

import torch
import torch.nn as nn

__all__ = [
    "LearnedNonLinear",
    "LearnedLinear",
    "Conventional",
]


class LearnedNonLinear(nn.Module):
    """Two-hidden-layer MLP with ELU nonlinearity mapping to rotation angles."""

    def __init__(self, n_layers: int, n_qubits: int) -> None:
        super().__init__()
        out_dim = n_layers * n_qubits * 3
        self.fc1 = nn.Linear(1, 10, bias=True)
        self.fc2 = nn.Linear(10, 10, bias=True)
        self.fc3 = nn.Linear(10, out_dim, bias=True)
        self.activ = nn.ELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 1)
        x = self.activ(self.fc1(x))
        x = self.activ(self.fc2(x))
        x = self.fc3(x)
        return x


class LearnedLinear(nn.Module):
    """Single linear layer mapping to rotation angles."""

    def __init__(self, n_layers: int, n_qubits: int) -> None:
        super().__init__()
        out_dim = n_layers * n_qubits * 3
        self.fc = nn.Linear(1, out_dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 1)
        return cast(torch.Tensor, self.fc(x))


class Conventional(nn.Module):
    """Fixed-weight linear mapping equivalent to repeating the input."""

    def __init__(self, n_layers: int, n_qubits: int) -> None:
        super().__init__()
        out_dim = n_layers * n_qubits * 3
        self.fc = nn.Linear(1, out_dim, bias=True)
        with torch.no_grad():
            self.fc.weight.copy_(torch.ones(out_dim, 1))
            self.fc.weight.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(-1, 1)
        return cast(torch.Tensor, self.fc(x))
