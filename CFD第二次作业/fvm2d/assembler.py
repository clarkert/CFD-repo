"""有限体积系数组装。

对单元 P 积分控制方程并用 Gauss 定理化为面积分:

    sum_faces [ F_f * phi_f - D_f * (phi_NB - phi_P) ] = 0

F_f = rho*(u.n)_f*A_f 是外法向质量通量 (正 = 流出)，
D_f = Gamma*A_f/delta_f 是扩散导纳，delta_f 为两节点间距
(内部面取两单元中心距，边界面取中心到面的距离)。

把 phi_f = cP*phi_P + cNB*phi_NB + cU*phi_U 代入并移项，得到
    a_P*phi_P = sum a_NB*phi_NB + b
    a_P  += F_f*cP + D_f
    a_NB += F_f*cNB - D_f
    a_U  += F_f*cU            (仅 QUICK, 可为负)

边界面用 phi_B = K*phi_P + M 消去未知量，且对流项取上游值:
    F_f < 0 (流入): F_f*phi_B = F_f*(K*phi_P + M)
    F_f > 0 (流出): F_f*phi_P
    扩散项始终用 phi_B: -D_f*(phi_B - phi_P)

系数数组按"行单元"索引: aE[i, j] 是第 (i, j) 行方程中 (i+1, j) 的系数。
"""

import numpy as np
from scipy.sparse import coo_matrix

from .schemes import face_weights


def assemble(g, props, scheme, bcs):
    """组装 A*phi = b，返回 (A, b)。"""
    Nx, Ny = g.Nx, g.Ny
    xc, xf, yc, yf = g.xc, g.xf, g.yc, g.yf
    rho, u, v, Gam = props["rho"], props["u"], props["v"], props["Gamma"]

    # ---- 面上的质量通量与扩散导纳 --------------------------------
    Fx = np.full((Nx + 1, Ny), 0.0)
    Fx[:] = (rho * u * g.dy)[None, :]
    Fy = np.full((Ny + 1, Nx), 0.0)
    Fy[:] = (rho * v * g.dx)[None, :]

    dsx = np.empty(Nx + 1)
    dsx[0] = xc[0] - xf[0]
    dsx[Nx] = xf[Nx] - xc[Nx - 1]
    dsx[1:Nx] = xc[1:] - xc[:-1]
    Dx = Gam * g.dy[None, :] / dsx[:, None]

    dsy = np.empty(Ny + 1)
    dsy[0] = yc[0] - yf[0]
    dsy[Ny] = yf[Ny] - yc[Ny - 1]
    dsy[1:Ny] = yc[1:] - yc[:-1]
    Dy = Gam * g.dx[None, :] / dsy[:, None]

    # ---- 边界条件 phi_B = K*phi_P + M -----------------------------
    Kw, Mw = bcs["west"].coefficients(Dx[0, :], -Fx[0, :], g.dy)
    Ke, Me = bcs["east"].coefficients(Dx[Nx, :], Fx[Nx, :], g.dy)
    Ks, Ms = bcs["south"].coefficients(Dy[0, :], -Fy[0, :], g.dx)
    Kn, Mn = bcs["north"].coefficients(Dy[Ny, :], Fy[Ny, :], g.dx)

    # ---- 系数数组 -------------------------------------------------
    aP = np.zeros((Nx, Ny))
    aE = np.zeros((Nx, Ny))
    aW = np.zeros((Nx, Ny))
    aN = np.zeros((Nx, Ny))
    aS = np.zeros((Nx, Ny))
    aEE = np.zeros((Nx, Ny))
    aWW = np.zeros((Nx, Ny))
    aNN = np.zeros((Nx, Ny))
    aSS = np.zeros((Nx, Ny))
    b = np.zeros((Nx, Ny))

    for i in range(Nx):
        # ================= 东界面 (外法向 +x) =================
        k = i + 1
        F = Fx[k, :]
        D = Dx[k, :]

        if i == Nx - 1:                       # 边界
            inflow = F < 0
            aP[i, :] += np.where(inflow, F * Ke, F) + D * (1 - Ke)
            b[i, :] += np.where(inflow, -F * Me, 0.0) + D * Me
        else:                                 # 内部面, NB = (i+1, j)
            xP, xE = xc[i], xc[i + 1]
            xu_a = xc[i - 1] if i > 0 else xf[0]
            xu_b = xc[i + 2] if i + 2 <= Nx - 1 else xf[Nx]

            cP, cE, cU = face_weights(scheme, xf[k], xP, xE, xu_a, xu_b, F)
            aP[i, :] += F * cP + D
            aE[i, :] += F * cE - D

            if cU is not None:                # QUICK 二次上游节点
                pos = F > 0
                jj = np.nonzero(pos)[0]       # 上游是 P, UU = (i-1, j)
                if jj.size:
                    if i > 0:
                        aW[i, jj] += F[jj] * cU[jj]
                    else:                     # UU 越界, 用西边界值
                        aP[i, jj] += F[jj] * cU[jj] * Kw[jj]
                        b[i, jj] -= F[jj] * cU[jj] * Mw[jj]
                jj = np.nonzero(~pos)[0]      # 上游是 E, UU = (i+2, j)
                if jj.size:
                    if i + 2 <= Nx - 1:
                        aEE[i, jj] += F[jj] * cU[jj]
                    else:                     # UU 越界, 用东边界值
                        aP[i, jj] += F[jj] * cU[jj] * Ke[jj]
                        b[i, jj] -= F[jj] * cU[jj] * Me[jj]

        # ================= 西界面 (外法向 -x) =================
        F = -Fx[i, :]
        D = Dx[i, :]

        if i == 0:                            # 边界
            inflow = F < 0
            aP[0, :] += np.where(inflow, F * Kw, F) + D * (1 - Kw)
            b[0, :] += np.where(inflow, -F * Mw, 0.0) + D * Mw
        else:                                 # 内部面, NB = (i-1, j)
            xP, xW = xc[i], xc[i - 1]
            xu_a = xc[i + 1] if i + 1 <= Nx - 1 else xf[Nx]
            xu_b = xc[i - 2] if i >= 2 else xf[0]

            cP, cW, cU = face_weights(scheme, xf[i], xP, xW, xu_a, xu_b, F)
            aP[i, :] += F * cP + D
            aW[i, :] += F * cW - D

            if cU is not None:
                pos = F > 0
                jj = np.nonzero(pos)[0]       # 上游是 P, UU = (i+1, j)
                if jj.size:
                    if i + 1 <= Nx - 1:
                        aE[i, jj] += F[jj] * cU[jj]
                    else:                     # UU 越界, 用东边界值
                        aP[i, jj] += F[jj] * cU[jj] * Ke[jj]
                        b[i, jj] -= F[jj] * cU[jj] * Me[jj]
                jj = np.nonzero(~pos)[0]      # 上游是 W, UU = (i-2, j)
                if jj.size:
                    if i >= 2:
                        aWW[i, jj] += F[jj] * cU[jj]
                    else:                     # UU 越界, 用西边界值
                        aW[i, jj] += F[jj] * cU[jj] * Kw[jj]
                        b[i, jj] -= F[jj] * cU[jj] * Mw[jj]

    for j in range(Ny):
        # ================= 北界面 (外法向 +y) =================
        k = j + 1
        F = Fy[k, :]
        D = Dy[k, :]

        if j == Ny - 1:                       # 边界
            inflow = F < 0
            aP[:, j] += np.where(inflow, F * Kn, F) + D * (1 - Kn)
            b[:, j] += np.where(inflow, -F * Mn, 0.0) + D * Mn
        else:                                 # 内部面, NB = (i, j+1)
            yP, yN = yc[j], yc[j + 1]
            xu_a = yc[j - 1] if j > 0 else yf[0]
            xu_b = yc[j + 2] if j + 2 <= Ny - 1 else yf[Ny]

            cP, cN, cU = face_weights(scheme, yf[k], yP, yN, xu_a, xu_b, F)
            aP[:, j] += F * cP + D
            aN[:, j] += F * cN - D

            if cU is not None:
                pos = F > 0
                ii = np.nonzero(pos)[0]       # 上游是 P, UU = (i, j-1)
                if ii.size:
                    if j > 0:
                        aS[ii, j] += F[ii] * cU[ii]
                    else:                     # UU 越界, 用南边界值
                        aP[ii, j] += F[ii] * cU[ii] * Ks[ii]
                        b[ii, j] -= F[ii] * cU[ii] * Ms[ii]
                ii = np.nonzero(~pos)[0]      # 上游是 N, UU = (i, j+2)
                if ii.size:
                    if j + 2 <= Ny - 1:
                        aNN[ii, j] += F[ii] * cU[ii]
                    else:                     # UU 越界, 用北边界值
                        aP[ii, j] += F[ii] * cU[ii] * Kn[ii]
                        b[ii, j] -= F[ii] * cU[ii] * Mn[ii]

        # ================= 南界面 (外法向 -y) =================
        F = -Fy[j, :]
        D = Dy[j, :]

        if j == 0:                            # 边界
            inflow = F < 0
            aP[:, 0] += np.where(inflow, F * Ks, F) + D * (1 - Ks)
            b[:, 0] += np.where(inflow, -F * Ms, 0.0) + D * Ms
        else:                                 # 内部面, NB = (i, j-1)
            yP, yS = yc[j], yc[j - 1]
            xu_a = yc[j + 1] if j + 1 <= Ny - 1 else yf[Ny]
            xu_b = yc[j - 2] if j >= 2 else yf[0]

            cP, cS, cU = face_weights(scheme, yf[j], yP, yS, xu_a, xu_b, F)
            aP[:, j] += F * cP + D
            aS[:, j] += F * cS - D

            if cU is not None:
                pos = F > 0
                ii = np.nonzero(pos)[0]       # 上游是 P, UU = (i, j+1)
                if ii.size:
                    if j + 1 <= Ny - 1:
                        aN[ii, j] += F[ii] * cU[ii]
                    else:                     # UU 越界, 用北边界值
                        aP[ii, j] += F[ii] * cU[ii] * Kn[ii]
                        b[ii, j] -= F[ii] * cU[ii] * Mn[ii]
                ii = np.nonzero(~pos)[0]      # 上游是 S, UU = (i, j-2)
                if ii.size:
                    if j >= 2:
                        aSS[ii, j] += F[ii] * cU[ii]
                    else:                     # UU 越界, 用南边界值
                        aS[ii, j] += F[ii] * cU[ii] * Ks[ii]
                        b[ii, j] -= F[ii] * cU[ii] * Ms[ii]

    A = _assemble_matrix(g, aP, aE, aW, aN, aS, aEE, aWW, aNN, aSS)
    return A, b.ravel()


def _assemble_matrix(g, aP, aE, aW, aN, aS, aEE, aWW, aNN, aSS):
    """9 个系数数组 -> CSR 矩阵。"""
    Nx, Ny = g.Nx, g.Ny
    ii, jj = np.meshgrid(np.arange(Nx), np.arange(Ny), indexing="ij")
    p = ii * Ny + jj

    rows, cols, vals = [], [], []
    for di, dj, a in ((0, 0, aP), (1, 0, aE), (-1, 0, aW), (0, 1, aN),
                      (0, -1, aS), (2, 0, aEE), (-2, 0, aWW),
                      (0, 2, aNN), (0, -2, aSS)):
        if not a.any():          # 中心/迎风用不到 aEE 等, 整块为 0 就跳过
            continue
        ni, nj = ii + di, jj + dj
        m = (ni >= 0) & (ni < Nx) & (nj >= 0) & (nj < Ny)
        rows.append(p[m])
        cols.append((ni * Ny + nj)[m])
        vals.append(a[m])

    A = coo_matrix((np.concatenate(vals), (np.concatenate(rows),
                                           np.concatenate(cols))),
                   shape=(Nx * Ny, Nx * Ny))
    return A.tocsr()
