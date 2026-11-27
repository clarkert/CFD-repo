import json
import os
from .Boundary import BC

def get_config():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    filepath = os.path.join(current_dir, "config.txt")
    
    with open(filepath, 'r', encoding='utf-8') as f:
        raw_config = json.load(f) 
    
    bc = dict(
        left = BC(BC.DIRICHLET, phi_D=raw_config["bc"]["left"]["phi_D"]),
        right = BC(BC.DIRICHLET, phi_D=raw_config["bc"]["right"]["phi_D"]),
        bottom = BC(BC.ADIABATIC),
        top = BC(BC.CONVECTIVE, 
                 phi0=raw_config["bc"]["top"]["phi0"], 
                 h=raw_config["bc"]["top"]["h"])
    )
    
    return {
        "Nx": raw_config["Nx"], "Ny": raw_config["Ny"],
        "Lx": raw_config["Lx"], "Ly": raw_config["Ly"], "r": raw_config["r"],
        "Gamma": raw_config["Gamma"], "source": raw_config["source"],
        "bc": bc
    }