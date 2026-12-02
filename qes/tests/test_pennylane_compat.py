"""Minimal PennyLane/Torch compatibility checks for experiment 2.

These tests do not train a model or touch experiment data. They only verify
that the 6-qubit statevector path used by PQC V1 can run forward, compute a
Torch gradient, and update parameters.
"""

from __future__ import annotations

import pytest

qml = pytest.importorskip("pennylane")
torch = pytest.importorskip("torch")


def _circuit(device):
    @qml.qnode(device, interface="torch", diff_method="backprop")
    def circuit(x, weights):
        for layer in range(2):
            for wire in range(6):
                qml.RY(x[wire], wires=wire)
            for wire in range(6):
                qml.RY(weights[layer, wire], wires=wire)
            for wire in range(6):
                qml.CNOT(wires=[wire, (wire + 1) % 6])
        return [qml.expval(qml.PauliZ(wire)) for wire in range(6)]

    return circuit


def test_default_qubit_forward_gradient_and_update():
    device = qml.device("default.qubit", wires=6)
    circuit = _circuit(device)
    x = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=torch.float64)
    weights = torch.zeros((2, 6), dtype=torch.float64, requires_grad=True)

    expectations = torch.stack(circuit(x, weights))
    assert expectations.shape == (6,)
    assert torch.isfinite(expectations).all()

    expectations.sum().backward()
    assert weights.grad is not None
    assert torch.isfinite(weights.grad).all()
    assert float(weights.grad.norm()) > 0.0

    before = weights.detach().clone()
    torch.optim.Adam([weights], lr=0.01).step()
    assert torch.isfinite(weights).all()
    assert not torch.equal(weights.detach(), before)


def test_lightning_device_is_available():
    device = qml.device("lightning.qubit", wires=6)
    assert len(device.wires) == 6
