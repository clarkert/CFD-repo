"""求解一次：建网格 -> 组装 -> 直接求解 -> 返回残差。"""

import numpy as np
from scipy.sparse.linalg import spsolve

from .assembler import assemble
from .grid import make_grid


def solve(case, scheme, N, r=1.0):
    """求解一个工况，返回 (grid, phi, residual)。

    case 是一个字典，需要有 u, v, Gamma, bcs 四项 (可选 rho,默认 1.0)。
    """
    g = make_grid(1.0, 1.0, N, N, r)
    props = dict(rho=case.get("rho", 1.0), u=case["u"], v=case["v"],
                 Gamma=case["Gamma"])
    A, b = assemble(g, props, scheme, case["bcs"])
    phi = spsolve(A.tocsc(), b).reshape(N, N)
    residual = float(np.abs(A @ phi.ravel() - b).max())
    return g, phi, residual


def tag(case, scheme, N, r):
    """结果文件名: case3_quick_N100_r1.05"""
    return f"{case}_{scheme}_N{N}_" + ("r1" if r == 1.0 else f"r{r:g}")
