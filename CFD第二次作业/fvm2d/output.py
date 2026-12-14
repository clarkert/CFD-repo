"""结果输出，全部为 CSV。

    <tag>.csv      三列 x, y, phi  (单精度输出，numpy/pandas 直接读)
    summary.csv    每个工况一行: 极值与残差
    diagonals/     每个 (工况, 格式) 一个文件，列出各网格的对角线剖面
"""

import numpy as np


def write_field_csv(path, g, phi):
    """把单元中心坐标与 phi 写成三列长表。"""
    xx, yy = np.meshgrid(g.xc, g.yc, indexing="ij")
    np.savetxt(path, np.column_stack([xx.ravel(), yy.ravel(), phi.ravel()]),
               delimiter=",", header="x,y,phi", comments="", fmt="%.6g")


def write_summary_csv(path, rows):
    """把若干字典写成一个 CSV 表。"""
    keys = list(rows[0])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(",".join(keys) + "\n")
        for row in rows:
            fh.write(",".join(_fmt(row[k]) for k in keys) + "\n")


def _fmt(v):
    return f"{v:.6g}" if isinstance(v, float) else str(v)


def write_diagonal_csv(path, items):
    """items = [(tag, s, phi), ...]，写成 s_norm 加若干列。"""
    s = items[0][1]
    header = "s_norm," + ",".join(t for t, _, _ in items)
    data = np.column_stack([s] + [p for _, _, p in items])
    np.savetxt(path, data, delimiter=",", header=header, comments="")
