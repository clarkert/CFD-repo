from diffusion_solver import config
from diffusion_solver.mesh import Mesh
from diffusion_solver.coeff import Coeff
from diffusion_solver.solver import solve
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

cfg  = config.get_config()
mesh = Mesh(Lx=cfg["Lx"], Nx=cfg["Nx"], r=cfg["r"], Ly=cfg["Ly"], Ny=cfg["Ny"])
x,y = mesh.grid()
coeff = Coeff(mesh, cfg["bc"], cfg["Gamma"], cfg["source"])

phi, hist = solve(coeff, mesh, tol=1e-8, max_iter=5000, alpha=1.0)

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(6, 4), dpi=250)
cf = ax.contourf(y,x, phi, levels=70, cmap="jet", alpha=1.0, antialiased=True)
cs = ax.contour(y, x, phi,
                levels=10,   
                colors="white",             
                linewidths=0.4)
ax.clabel(cs, inline=True, fmt="%.0f", fontsize=5)
cbar = plt.colorbar(cf, ax=ax, shrink=0.82, pad=0.06)
cbar.set_label("Temperature (K)", fontsize=7, labelpad=4)
cbar.ax.tick_params(labelsize=6)

ax.set_xlabel("X (m)", fontsize=7)
ax.set_ylabel("Y (m)", fontsize=7)
ax.tick_params(labelsize=6)
ax.set_aspect("equal")

plt.tight_layout()
#plt.savefig(f"temp{get_config.Nx}.png", dpi=600, bbox_inches="tight") #若需要图片，请取消注释
plt.show()
print(phi)
