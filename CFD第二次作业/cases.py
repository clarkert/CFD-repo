"""四个计算工况。

每个工况是一个字典:
    Gamma, u, v   物理参数 (rho 默认 1.0)
    bcs           四条边的边界条件
    runs          要算的 (N, r) 组合
    schemes       要用的离散格式
"""

from fvm2d.boundaries import Adiabatic, Convective, Dirichlet
from fvm2d.schemes import SCHEMES

# 四周定温 (Case 1/3/4)
FIXED = {"west": Dirichlet(100.0), "east": Dirichlet(0.0),
         "south": Dirichlet(0.0), "north": Dirichlet(100.0)}

UNIFORM = [(10, 1.0), (40, 1.0), (100, 1.0), (300, 1.0)]

CASES = {
    # 纯对流
    "case1": dict(Gamma=0.0, u=2.0, v=2.0, bcs=FIXED,
                  runs=UNIFORM, schemes=SCHEMES),

    # 与作业 1 对比: 网格 r=1.05、边界条件与作业 1 相同
    "case2": dict(Gamma=20.0, u=30.0, v=30.0,
                  bcs={"west": Dirichlet(10.0), "east": Dirichlet(100.0),
                       "south": Adiabatic(),
                       "north": Convective(h=10.0, phi0=300.0)},
                  runs=[(10, 1.05), (20, 1.05), (40, 1.05), (80, 1.05)],
                  schemes=SCHEMES),

    # 对流扩散
    "case3": dict(Gamma=5.0, u=2.0, v=2.0, bcs=FIXED,
                  runs=UNIFORM, schemes=SCHEMES),

    # 网格影响: (a) 10x10 下变 r  (b) r=1.05 下加密
    "case4": dict(Gamma=5.0, u=2.0, v=2.0, bcs=FIXED,
                  runs=[(10, 1.0), (10, 1.05), (10, 1.2), (10, 1.5),
                        (40, 1.05), (100, 1.05), (300, 1.05)],
                  schemes=SCHEMES),
}
