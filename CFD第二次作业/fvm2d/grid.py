"""对称几何膨胀网格。"""

from collections import namedtuple

import numpy as np

Grid = namedtuple("Grid", "Lx Ly Nx Ny dx xf xc dy yf yc")


def graded_1d(L, n, r):
    """返回 (单元宽度, 界面坐标, 单元中心)。

    前 n/2 个单元宽度为公比 r 的等比数列、其和等于 L/2，后一半镜像对称；
    r = 1 即均匀网格。
    """
    if r == 1.0:
        d = np.full(n, L / n)
    else:
        h = n // 2
        d1 = (1 - r) / (1 - r ** h) * L / 2
        first = d1 * r ** np.arange(h)
        d = np.concatenate([first, first[::-1]])
    d *= L / d.sum()          # 消除累加舍入，保证 sum(d) = L
    f = np.concatenate(([0.0], np.cumsum(d)))
    return d, f, 0.5 * (f[:-1] + f[1:])


def make_grid(Lx, Ly, Nx, Ny, r=1.0):
    dx, xf, xc = graded_1d(Lx, Nx, r)
    dy, yf, yc = graded_1d(Ly, Ny, r)
    return Grid(Lx, Ly, Nx, Ny, dx, xf, xc, dy, yf, yc)
