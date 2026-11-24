"""Minimal 6-qubit PQC V1 for set-utility prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

try:
    import pennylane as qml
except ImportError as exc:  # pragma: no cover - environment guard
    qml = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None


@dataclass(frozen=True)
class PQCConfig:
    n_qubits: int = 6
    n_layers: int = 2
    ring: bool = True
    device: str = "default.qubit"


class PQCSetModel(nn.Module):
    """Angle-encoded PQC with empty-set anchoring.

    Input x is standardized (N, 6); angles are pi/2*tanh(x). The readout is
    affine on six Z expectations, and the empty-set prediction is subtracted.
    """

    def __init__(self, config: PQCConfig | None = None):
        super().__init__()
        if qml is None:
            raise ImportError("PennyLane is required") from _IMPORT_ERROR
        self.config = config or PQCConfig()
        if self.config.n_qubits != 6:
            raise ValueError("V1 supports exactly 6 qubits")
        self.weights = nn.Parameter(
            torch.zeros(self.config.n_layers, self.config.n_qubits, dtype=torch.float64)
        )
        with torch.no_grad():
            self.weights.normal_(0.0, 0.01)
        self.w_q = nn.Parameter(torch.ones(self.config.n_qubits, dtype=torch.float64))
        self.bias = nn.Parameter(torch.zeros((), dtype=torch.float64))
        device = qml.device(self.config.device, wires=self.config.n_qubits)
        self._qnode = self._make_qnode(device)

    def _make_qnode(self, device):
        n = self.config.n_qubits
        layers = self.config.n_layers
        ring = self.config.ring

        @qml.qnode(device, interface="torch", diff_method="backprop")
        def circuit(angles, weights):
            for layer in range(layers):
                for wire in range(n):
                    qml.RY(angles[wire], wires=wire)
                for wire in range(n):
                    qml.RY(weights[layer, wire], wires=wire)
                if ring:
                    for wire in range(n):
                        qml.CNOT(wires=[wire, (wire + 1) % n])
            return [qml.expval(qml.PauliZ(wire)) for wire in range(n)]

        return circuit

    def _expectations(self, x_standardized: torch.Tensor) -> torch.Tensor:
        angles = (np.pi / 2.0) * torch.tanh(x_standardized)
        rows = [torch.stack(self._qnode(angles[i], self.weights)) for i in range(angles.shape[0])]
        return torch.stack(rows)

    def forward(self, x_standardized: torch.Tensor, empty_standardized: torch.Tensor) -> torch.Tensor:
        if x_standardized.ndim != 2 or x_standardized.shape[1] != 6:
            raise ValueError("x_standardized must have shape (N, 6)")
        if empty_standardized.shape != x_standardized.shape:
            raise ValueError("empty_standardized must have the same shape as x_standardized")
        q = self._expectations(x_standardized)
        q_empty = self._expectations(empty_standardized)
        g = q @ self.w_q + self.bias
        g_empty = q_empty @ self.w_q + self.bias
        return g - g_empty
