"""三种格式的界面权重  phi_f = cP*phi_P + cNB*phi_NB + cU*phi_U 。

    central : 两侧中心线性插值, 权重按界面真实位置取
    upwind  : 取上游单元值
    quick   : 过 (二次上游, 上游, 下游) 三点的抛物线插值

cU 只有 QUICK 非零, 其位置由通量符号决定 (见 face_weights)。
"""

import numpy as np

SCHEMES = ("central", "upwind", "quick")


def lin_weights(xf, xp, xnb):
    """线性插值权重 (w_P, w_NB)。"""
    wp = (xf - xnb) / (xp - xnb)
    return wp, 1.0 - wp


def quad_weights(xu, xup, xdn, xf):
    """三点 Lagrange 权重 (w_u, w_up, w_down), 在 xf 处取值。"""
    wu = (xf - xup) * (xf - xdn) / ((xu - xup) * (xu - xdn))
    wup = (xf - xu) * (xf - xdn) / ((xup - xu) * (xup - xdn))
    wdn = (xf - xu) * (xf - xup) / ((xdn - xu) * (xdn - xup))
    return wu, wup, wdn


def face_weights(scheme, xf, xp, xnb, xu_a, xu_b, F):
    """一条面上的权重数组 (cP, cNB, cU)。

    F 是外法向质量通量, 决定哪一侧在上游:
        F > 0 : 上游是 P , 二次上游节点在 xu_a 处, 模板 (xu_a, P, NB)
        F < 0 : 上游是 NB, 二次上游节点在 xu_b 处, 模板 (xu_b, NB, P)
    """
    if scheme == "upwind":
        cP = np.where(F > 0, 1.0, 0.0)
        return cP, 1.0 - cP, None

    if scheme == "central":
        wp, wnb = lin_weights(xf, xp, xnb)
        return np.full_like(F, wp), np.full_like(F, wnb), None

    wa_u, wa_up, wa_dn = quad_weights(xu_a, xp, xnb, xf)
    wb_u, wb_up, wb_dn = quad_weights(xu_b, xnb, xp, xf)
    pos = F > 0
    return (np.where(pos, wa_up, wb_dn),
            np.where(pos, wa_dn, wb_up),
            np.where(pos, wa_u, wb_u))
