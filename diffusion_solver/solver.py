import numpy as np

from .TDMA import TDMA

AP, AE, AW, AN, AS, B = range(6)


# -------------------------------沿 x 逐行扫--------------------------------------
def sweep_x(coeff, phi, alpha=1.0):
    Ny, Nx = phi.shape

    for i in range(Ny):
        d = coeff[B][i].copy()              
        if i > 0:
            d += coeff[AS][i] * phi[i - 1]  
        if i < Ny - 1:
            d += coeff[AN][i] * phi[i + 1]  

        a = -coeff[AW][i]   
        b = coeff[AP][i]    
        c = -coeff[AE][i]   

        phi_new = TDMA(a, b, c, d)[0]

        if alpha == 1.0:
            phi[i] = phi_new
        else:                               
            phi[i] += alpha * (phi_new - phi[i])


# ---------------------------- 沿 y 逐列扫------------------------------------------
def sweep_y(coeff, phi, alpha=1.0):
    Ny, Nx = phi.shape

    for j in range(Nx):
        d = coeff[B][:, j].copy()
        if j > 0:
            d += coeff[AW][:, j] * phi[:, j - 1]
        if j < Nx - 1:
            d += coeff[AE][:, j] * phi[:, j + 1]

        a = -coeff[AS][:, j]   
        b = coeff[AP][:, j]
        c = -coeff[AN][:, j]   #

        phi_new = TDMA(a, b, c, d)[0]

        if alpha == 1.0:
            phi[:, j] = phi_new
        else:
            phi[:, j] += alpha * (phi_new - phi[:, j])


# ------------------------------- 残差-------------------------------------------
def residual(coeff, phi):
    R = coeff[AP] * phi - coeff[B]
    R[1:, :]  -= coeff[AS][1:, :] * phi[:-1, :]
    R[:-1, :] -= coeff[AN][:-1, :] * phi[1:, :]
    R[:, 1:]  -= coeff[AW][:, 1:] * phi[:, :-1]
    R[:, :-1] -= coeff[AE][:, :-1] * phi[:, 1:]
    return R


# ------------------------------ 主循环---------------------------------------------
def solve(coeff, mesh, tol=1e-8, max_iter=200, alpha=1.0, phi0=None, verbose=True):
    Ny, Nx = mesh.Ny, mesh.Nx
    phi = (np.zeros((Ny, Nx), dtype=float) if phi0 is None
           else np.array(phi0, dtype=float, copy=True))

    hist = []
    for it in range(1, max_iter + 1):
        phi_old = phi.copy()

        sweep_x(coeff, phi, alpha)
        sweep_y(coeff, phi, alpha)

        res = np.max(np.abs(residual(coeff, phi)))
        dmax = np.max(np.abs(phi - phi_old))
        hist.append(res)

        if verbose and (it <= 3 or it % 10 == 0 or res < tol):
            print(f"  iter {it:4d}   max|R| = {res:.3e}   max|dphi| = {dmax:.3e}")

        if res < tol:
            if verbose:
                print(f"  收敛：{it} 次迭代,max|R| = {res:.3e}")
            return phi, hist

    raise RuntimeError(f"{max_iter} 次迭代未收敛,max|R| = {res:.3e}")
