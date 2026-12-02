"""方案 C：集合效用模型（Deep Sets 与低阶对照）。

只在 GPU 环境 `des_qe_ds` 中使用；主环境不装 torch，因此这里做可选导入，
保证 `import qe.sets_model` 在无 torch 时也能安全失败/跳过。
"""

from __future__ import annotations

import numpy as np

try:  # pragma: no cover - 取决于环境
    import torch
    from torch import nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


def _mlp(in_dim: int, hidden: int, out_dim: int):
    return nn.Sequential(
        nn.Linear(in_dim, hidden), nn.ReLU(),
        nn.Linear(hidden, hidden), nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


if torch is not None:

    class DeepSets(nn.Module):
        """U(S) = rho(sum_i phi(z_i), c) - rho(0, c)，保证空集输出为 0。"""

        def __init__(self, node_dim: int, ctx_dim: int, hidden: int = 32):
            super().__init__()
            self.phi = _mlp(node_dim, hidden, hidden)
            self.rho = _mlp(hidden + ctx_dim, hidden, 1)

        def forward(self, z, ctx, mask=None):
            # z: (B, N, F)  ctx: (B, C)  mask: (B, N) bool
            h = self.phi(z)
            if mask is None:
                pooled = h.sum(dim=1)
            else:
                pooled = (h * mask.unsqueeze(-1)).sum(dim=1)
            zero = torch.zeros_like(pooled)
            return (self.rho(torch.cat([pooled, ctx], dim=-1))
                    - self.rho(torch.cat([zero, ctx], dim=-1))).squeeze(-1)

    class AdditiveSet(nn.Module):
        """单节点加性对照：g(z_i, c) 逐节点输出后求和，保持对集合加性。"""

        def __init__(self, node_dim: int, ctx_dim: int = 0, hidden: int = 32):
            super().__init__()
            self.ctx_dim = ctx_dim
            self.phi = _mlp(node_dim + ctx_dim, hidden, hidden)
            self.head = nn.Linear(hidden, 1)

        def forward(self, z, ctx=None, mask=None):
            if self.ctx_dim:
                if ctx is None:
                    raise ValueError("该加性模型需要上下文 c")
                c = ctx.unsqueeze(1).expand(-1, z.shape[1], -1)
                z = torch.cat([z, c], dim=-1)
            scores = self.head(self.phi(z)).squeeze(-1)
            if mask is not None:
                scores = scores * mask
            return scores.sum(dim=1)
else:  # pragma: no cover
    class DeepSets:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("需要 torch：请在 des_qe_ds 环境中运行")

    class AdditiveSet:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs):
            raise ImportError("需要 torch：请在 des_qe_ds 环境中运行")


def second_order_features(z: np.ndarray) -> np.ndarray:
    """对称的两两特征：z_i + z_j 与 |z_i - z_j|，再展平。"""
    n, f = z.shape
    out = np.zeros((n, n, 2 * f), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            out[i, j, :f] = z[i] + z[j]
            out[i, j, f:] = np.abs(z[i] - z[j])
    return out
