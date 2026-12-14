"""双线性插值与对角线剖面。"""

import numpy as np


def interp_bilinear(g, phi, xq, yq):
    """在单元中心数据上做双线性插值 (超出范围时取端点)。"""
    xc, yc = g.xc, g.yc
    x = np.clip(xq, xc[0], xc[-1])
    y = np.clip(yq, yc[0], yc[-1])
    ix = np.clip(np.searchsorted(xc, x) - 1, 0, len(xc) - 2)
    iy = np.clip(np.searchsorted(yc, y) - 1, 0, len(yc) - 2)
    tx = (x - xc[ix]) / (xc[ix + 1] - xc[ix])
    ty = (y - yc[iy]) / (yc[iy + 1] - yc[iy])
    return ((1 - tx) * (1 - ty) * phi[ix, iy]
            + tx * (1 - ty) * phi[ix + 1, iy]
            + (1 - tx) * ty * phi[ix, iy + 1]
            + tx * ty * phi[ix + 1, iy + 1])


def diagonal_profile(g, phi, n=241):
    """左上角 (0, Ly) 到右下角 (Lx, 0) 对角线上的 phi。

    返回 (s_norm, phi)，s_norm 为从左上角出发的归一化弧长。
    """
    t = np.linspace(0.0, 1.0, n)
    s = t * np.hypot(g.Lx, g.Ly)
    return s / s[-1], interp_bilinear(g, phi, t * g.Lx, (1 - t) * g.Ly)
