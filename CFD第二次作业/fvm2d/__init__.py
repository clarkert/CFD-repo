"""二维稳态对流-扩散方程的有限体积求解器。

模块
    grid        对称几何膨胀网格
    boundaries  三类边界条件 (Dirichlet / Convective / Adiabatic)
    schemes     中心差分、迎风、QUICK 的界面权重
    assembler   系数组装
    solve       组装 + 直接求解
    postproc    对角线剖面
    output      CSV 输出
"""

from .assembler import assemble
from .boundaries import Adiabatic, Convective, Dirichlet
from .grid import Grid, graded_1d, make_grid
from .postproc import diagonal_profile, interp_bilinear
from .schemes import SCHEMES, face_weights, lin_weights, quad_weights
from .solve import solve, tag

__all__ = [
    "make_grid", "Grid", "graded_1d",
    "Dirichlet", "Convective", "Adiabatic",
    "face_weights", "lin_weights", "quad_weights", "SCHEMES",
    "assemble", "solve", "tag",
    "diagonal_profile", "interp_bilinear",
]
