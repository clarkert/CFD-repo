"""画图：二维场分布、对角线剖面、格式与网格对比。

    python plot_results.py

从 results/ 下的 CSV 读数据，输出到 figures/。
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm

from fvm2d import make_grid

FIG = "figures"
LABEL = {"central": "Central difference", "upwind": "Upwind", "quick": "QUICK"}
COLOR = {"central": "C0", "upwind": "C1", "quick": "C2"}


# ---------------------------------------------------------------- 读数据
def tag(case, scheme, N, r):
    return f"{case}_{scheme}_N{N}_" + ("r1" if r == 1.0 else f"r{r:g}")


def load_field(t):
    """三列 CSV -> (x, y, phi)"""
    d = np.loadtxt(f"results/fields/{t}.csv", delimiter=",", skiprows=1)
    x, y = np.unique(d[:, 0]), np.unique(d[:, 1])
    return x, y, d[:, 2].reshape(len(x), len(y))


def load_diag(case, scheme):
    """{tag: (s, phi)}"""
    path = f"results/diagonals/{case}_{scheme}.csv"
    cols = open(path, encoding="utf-8").readline().strip().split(",")[1:]
    d = np.loadtxt(path, delimiter=",", skiprows=1)
    return {c: (d[:, 0], d[:, i + 1]) for i, c in enumerate(cols)}


# ---------------------------------------------------------------- 单个场
def field_axes(ax, x, y, phi, levels, title):
    ax.contourf(x, y, phi.T, levels=levels, cmap="turbo")
    ax.contour(x, y, phi.T, levels=levels[1:-1][::4], colors="k",
               linewidths=0.35, alpha=0.55)
    ax.plot([0, 1], [1, 0], "w--", lw=0.9)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title(title, fontsize=9)
    ax.tick_params(labelsize=7)


def fig_fields(case, runs, schemes, fname, title):
    data = {(i, k): load_field(tag(case, s, N, r))
            for i, s in enumerate(schemes)
            for k, (N, r) in enumerate(runs)}
    lo = min(v[2].min() for v in data.values())
    hi = max(v[2].max() for v in data.values())
    pad = 0.03 * (hi - lo)
    levels = np.linspace(lo - pad, hi + pad, 25)

    fig, axes = plt.subplots(len(schemes), len(runs),
                             figsize=(2.9 * len(runs) + 1.2,
                                      3.0 * len(schemes) + 0.6), squeeze=False)
    for i, s in enumerate(schemes):
        for k, (N, r) in enumerate(runs):
            col = f"N={N}" + ("" if r == 1.0 else f", r={r:g}")
            field_axes(axes[i][k], *data[(i, k)], levels, col)
            if k == 0:
                axes[i][k].set_ylabel(LABEL[s], fontsize=9)

    cax = fig.add_axes([0.25, 0.02, 0.5, 0.022])
    m = cm.ScalarMappable(cmap="turbo", norm=plt.Normalize(lo, hi))
    fig.colorbar(m, cax=cax, orientation="horizontal", label=r"$\phi$")
    fig.suptitle(title, fontsize=11)
    fig.savefig(f"{FIG}/{fname}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_diagonal(case, runs, schemes, fname, title):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.4))
    axes = axes.ravel()
    for a, s in enumerate(schemes):
        ax = axes[a]
        d = load_diag(case, s)
        for (N, r) in runs:
            lbl = f"N={N}" + ("" if r == 1.0 else f", r={r:g}")
            ax.plot(*d[tag(case, s, N, r)], lw=1.4, label=lbl)
        ax.set_title(LABEL[s], fontsize=10)
        ax.set_xlabel(r"$s$ (from the top-left corner)")
        ax.set_ylabel(r"$\phi$ on the diagonal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)

    ax = axes[3]
    N, r = runs[-1]
    for s in schemes:
        ax.plot(*load_diag(case, s)[tag(case, s, N, r)], lw=1.6,
                label=LABEL[s], color=COLOR[s])
    ax.set_title(f"All schemes, N={N}", fontsize=10)
    ax.set_xlabel(r"$s$")
    ax.set_ylabel(r"$\phi$ on the diagonal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(f"{FIG}/{fname}", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- 网格图
def fig_grid():
    rs = (1.0, 1.05, 1.2, 1.5)
    n = 10
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))

    ax = axes[0]
    for r in rs:
        g = make_grid(1, 1, n, n, r)
        ax.plot(np.arange(n) + 0.5, g.dx, "o-", ms=4, label=f"r = {r:g}")
    ax.set_xlabel("cell index  i")
    ax.set_ylabel(r"cell width  $dx_i$")
    ax.set_title(f"Cell widths of the graded grid (N = {n})", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    g = make_grid(1, 1, n, n, 1.5)
    for x in g.xf:
        ax.axvline(x, color="0.35", lw=0.7)
    for y in g.yf:
        ax.axhline(y, color="0.35", lw=0.7)
    ax.set_aspect("equal")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title("Graded mesh, N = 10, r = 1.5", fontsize=10)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    fig.tight_layout()
    fig.savefig(f"{FIG}/fig_grid.png", dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- Case 1 / 3
def fig_case1_vs_case3():
    schemes = ("central", "upwind", "quick")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, s in enumerate(schemes):
        ax = axes[a]
        d1, d3 = load_diag("case1", s), load_diag("case3", s)
        for (N, r) in [(10, 1.0), (40, 1.0), (100, 1.0), (300, 1.0)]:
            ax.plot(*d1[tag("case1", s, N, r)], lw=1.0, ls="--",
                    color=COLOR[s], alpha=0.45)
            ax.plot(*d3[tag("case3", s, N, r)], lw=1.6, color=COLOR[s])
        ax.plot([], [], "k--", lw=1.0, label=r"Case 1 ($\Gamma=0$)")
        ax.plot([], [], "k-", lw=1.6, label=r"Case 3 ($\Gamma=5$)")
        ax.set_title(LABEL[s], fontsize=10)
        ax.set_xlabel(r"$s$")
        ax.set_ylabel(r"$\phi$ on the diagonal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Diagonal profiles: pure convection (Case 1) vs "
                 "convection-diffusion (Case 3), N = 10 ... 300", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{FIG}/fig_case1_vs_case3.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- Case 4
def fig_case4():
    schemes = ("central", "upwind", "quick")
    rs = (1.0, 1.05, 1.2, 1.5)

    fig_fields("case4", [(10, r) for r in rs], schemes,
               "fig_case4_r_fields.png",
               "Case 4(a) - effect of the grid grading, N = 10")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, s in enumerate(schemes):
        ax = axes[a]
        d = load_diag("case4", s)
        for r in rs:
            ax.plot(*d[tag("case4", s, 10, r)], lw=1.5, label=f"r = {r:g}")
        ax.set_title(LABEL[s] + ",  N = 10", fontsize=10)
        ax.set_xlabel(r"$s$")
        ax.set_ylabel(r"$\phi$ on the diagonal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Case 4(a) - influence of the expansion factor r "
                 "(10x10 grid)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{FIG}/fig_case4_r_diagonal.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    ns = [(10, 1.05), (40, 1.05), (100, 1.05), (300, 1.05)]
    fig_fields("case4", ns, schemes, "fig_case4_N_fields.png",
               "Case 4(b) - grid refinement on the graded grid, r = 1.05")

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for a, s in enumerate(schemes):
        ax = axes[a]
        d = load_diag("case4", s)
        for (N, r) in ns:
            ax.plot(*d[tag("case4", s, N, r)], lw=1.4, label=f"N = {N}")
        ax.set_title(LABEL[s] + ",  r = 1.05", fontsize=10)
        ax.set_xlabel(r"$s$")
        ax.set_ylabel(r"$\phi$ on the diagonal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Case 4(b) - influence of the grid resolution (r = 1.05)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(f"{FIG}/fig_case4_N_diagonal.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- main
def main():
    os.makedirs(FIG, exist_ok=True)
    schemes = ("central", "upwind", "quick")
    uniform = [(10, 1.0), (40, 1.0), (100, 1.0), (300, 1.0)]

    fig_grid()
    print("figures/fig_grid.png")

    fig_fields("case1", uniform, schemes, "fig_case1_fields.png",
               r"Case 1 - pure convection ($\Gamma=0$, $u=v=2$)")
    fig_diagonal("case1", uniform, schemes, "fig_case1_diagonal.png",
                 "Case 1 - diagonal profiles (pure convection)")
    print("figures/fig_case1_*.png")

    fig_fields("case3", uniform, schemes, "fig_case3_fields.png",
               r"Case 3 - convection-diffusion ($\Gamma=5$, $u=v=2$)")
    fig_diagonal("case3", uniform, schemes, "fig_case3_diagonal.png",
                 "Case 3 - diagonal profiles (convection-diffusion)")
    print("figures/fig_case3_*.png")

    fig_case1_vs_case3()
    print("figures/fig_case1_vs_case3.png")

    c2 = [(10, 1.05), (20, 1.05), (40, 1.05), (80, 1.05)]
    fig_fields("case2", c2, schemes, "fig_case2_fields.png",
               r"Case 2 - convection-diffusion ($\Gamma=20$, $u=v=30$)")
    fig_diagonal("case2", c2, schemes, "fig_case2_diagonal.png",
                 r"Case 2 - diagonal profiles ($\Gamma=20$, $u=v=30$)")
    print("figures/fig_case2_*.png")

    fig_case4()
    print("figures/fig_case4_*.png")


if __name__ == "__main__":
    main()
