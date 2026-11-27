import numpy as np

class BC:
    """
    边界条件:不同边界条件会有不同效果\\
    第一类边界条件(Dirichlet)\\
    绝热条件(adiabatic)\\
    对流条件(convective)
    """
    ##将边界写入class
    DIRICHLET = 'dirichlet'
    ADIABATIC = "adiabatic"
    CONVECTIVE = "convective"

    def __init__(self,kind,phi_D=None,h=None,phi0 = None):
        self.kind = kind
        self.phi_D = phi_D   #表示第一类边界条件，Dirichlet条件
        self.h = h
        self.phi0 = phi0

    def coeffs(self,A,cd,Gamma):
        if self.kind == self.DIRICHLET:
            dap  = Gamma*A/cd       #A表示接触面面积，dap表示ap的增量
            db = dap*self.phi_D #db表示b的增加
            return dap,db

        if self.kind == self.ADIABATIC:
            return 0.0,0.0

        if self.kind == self.CONVECTIVE:
            ab = self.h*A
            return ab,ab*self.phi0
        raise ValueError(f"未知边界类型{self.kind}")

    def __repr__(self):
        return f"BC{self.kind}"