import numpy as np
import matplotlib.pyplot as plt

class Mesh():
    def __init__(self,Lx,Nx,r,Ly=None,Ny=None):
        if Ly is None:Ly = Lx
        if Ny is None:Ny = Nx
        assert Nx%2==0 and Ny%2==0, "Nx,Ny必为偶数"
        assert r>=1.0,"膨胀因子必须大于等于1"
        self.Lx = Lx
        self.Ly = Ly
        self.Nx = Nx
        self.Ny = Ny
        self.r = r
        #face的位置
        self.X = self._faces(self.Lx,self.Nx)
        self.Y = self._faces(self.Ly,self.Ny)
        #cell的中心
        self.cx = 0.5*(self.X[:-1]+self.X[1:])
        self.cy = 0.5*(self.Y[:-1]+self.Y[1:])
        #距离
        self.dx = (self.X[1:]-self.X[:-1])
        self.dy = (self.Y[1:]-self.Y[:-1])
        
    def _faces(self,L,N):
        half = N//2
        if self.r == 1:
            return np.linspace(0.0,L,N+1)
        d = (1-self.r)*L/(2*(1-self.r**(N/2)))
        nodes=[0.0]
        step = d
        for _ in range(half):
            nextstep = nodes[-1]+step
            nodes.append(nextstep)
            step *=self.r
        nodes[-1]=L/2
        full_node = np.array(nodes+[L-c for c in nodes[-2::-1]])
        return full_node

    def center(self):
        return self.dx,self.dy,self.cx,self.cy

    def grid(self):
       return np.meshgrid(self.cy,self.cx,indexing="ij")




