"""Quantum/classical kernels and Nyström KRR for QK-0."""

from __future__ import annotations

import numpy as np
import pennylane as qml

N_QUBITS = 6


def encode_angles(x: np.ndarray) -> np.ndarray:
    return (np.pi / 2.0) * np.tanh(np.asarray(x, dtype=np.float64))


def _kernel_circuit(x, y, ring: bool):
    dev = qml.device("default.qubit", wires=N_QUBITS)

    @qml.qnode(dev, interface="numpy", diff_method=None)
    def circuit():
        for _ in range(2):
            qml.AngleEmbedding(x, wires=range(N_QUBITS), rotation="Y")
            if ring and _ == 0:
                for w in range(N_QUBITS):
                    qml.CNOT(wires=[w, (w + 1) % N_QUBITS])
        for _ in range(2):
            qml.AngleEmbedding(-np.asarray(y), wires=range(N_QUBITS), rotation="Y")
            if ring and _ == 0:
                # adjoint of the forward ring: reverse gate order
                for w in range(N_QUBITS - 1, -1, -1):
                    qml.CNOT(wires=[w, (w + 1) % N_QUBITS])
        return qml.probs(wires=range(N_QUBITS))

    return float(circuit()[0])


def quantum_kernel(x: np.ndarray, y: np.ndarray, ring: bool) -> float:
    return _kernel_circuit(encode_angles(x), encode_angles(y), ring)


def kernel_matrix(X: np.ndarray, Y: np.ndarray, kind: str) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    if kind in ("qk_a", "qk_b"):
        ring = kind == "qk_b"
        return np.array([[quantum_kernel(x, y, ring) for y in Y] for x in X])
    if kind == "rbf":
        d = ((X[:, None, :] - Y[None, :, :]) ** 2).sum(axis=2)
        gamma = 1.0 / max(np.median(d[d > 0]) if np.any(d > 0) else 1.0, 1e-12)
        return np.exp(-gamma * d)
    if kind == "poly":
        return ((X @ Y.T) / 6.0 + 1.0) ** 2
    if kind == "linear":
        return X @ Y.T
    raise ValueError(f"unknown kernel: {kind}")


class NystromKRR:
    def __init__(self, lam: float = 1.0, eps: float = 1e-8):
        self.lam = float(lam)
        self.eps = float(eps)

    def fit(self, K_nm: np.ndarray, K_mm: np.ndarray, y: np.ndarray) -> "NystromKRR":
        K_mm = (K_mm + K_mm.T) / 2.0 + self.eps * np.eye(len(K_mm))
        vals, vecs = np.linalg.eigh(K_mm)
        vals = np.maximum(vals, self.eps)
        self.inv_sqrt = (vecs * (1.0 / np.sqrt(vals))) @ vecs.T
        Phi = K_nm @ self.inv_sqrt
        self.w = np.linalg.solve(Phi.T @ Phi + self.lam * np.eye(Phi.shape[1]), Phi.T @ y)
        return self

    def predict(self, K_test_m: np.ndarray) -> np.ndarray:
        return (K_test_m @ self.inv_sqrt) @ self.w

    def state_dict(self) -> dict:
        return {"lam": np.array(self.lam), "eps": np.array(self.eps),
                "inv_sqrt": self.inv_sqrt, "w": self.w}

    @classmethod
    def from_state_dict(cls, state: dict) -> "NystromKRR":
        model = cls(lam=float(state["lam"]), eps=float(state["eps"]))
        model.inv_sqrt = np.asarray(state["inv_sqrt"])
        model.w = np.asarray(state["w"])
        return model


def empty_anchor(pred: np.ndarray, empty_pred: np.ndarray) -> np.ndarray:
    return np.asarray(pred) - np.asarray(empty_pred)
