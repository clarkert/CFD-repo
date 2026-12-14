"""三类边界条件，统一写成  phi_B = K * phi_P + M 。

D   : 边界面上的扩散导纳,  D = Gamma * A / delta
area: 边界面面积
"""

import numpy as np


class Dirichlet:
    """第一类边界, phi_B = value 固定。"""

    def __init__(self, value):
        self.value = value

    def coefficients(self, D, F, area):
        return np.zeros_like(D), np.full_like(D, float(self.value))


class Convective:
    """第三类边界, -Gamma dphi/dn = h (phi_B - phi0)。

    消去 phi_B 后等效换热系数为 1/(1/h + delta/Gamma)，
    即对流热阻与半格导热热阻串联。
    """

    def __init__(self, h, phi0):
        self.h = h
        self.phi0 = phi0

    def coefficients(self, D, F, area):
        H = self.h * area
        return D / (D + H), H * self.phi0 / (D + H)


class Adiabatic:
    """第二类边界, 绝热: phi_B = phi_P, 扩散通量为零。"""

    def coefficients(self, D, F, area):
        return np.ones_like(D), np.zeros_like(D)
