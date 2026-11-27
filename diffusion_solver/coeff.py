import numpy as np


def Coeff(mesh,bc,Gamma,source=0.0):
    dx,dy = mesh.dx,mesh.dy
    cx,cy = mesh.cx,mesh.cy
    Nx,Ny = mesh.Nx,mesh.Ny
    coeff = np.zeros([6,Ny,Nx])
    AP,AE,AW,AN,AS,b = range(6)

    #-----------东面和西面--------------------------
    Dx = Gamma*(dy[:,None])/(cx[1:]-cx[:-1])[None,:]
    assert Dx.shape == (Ny,Nx-1),"请检查Dx的形状"
    coeff[AE][:,:-1] += Dx
    coeff[AW][:,1:] +=Dx

    #---------北面和南面-------------------------------
    Dy = Gamma*(dx[None,:])/(cy[1:]-cy[:-1])[:,None]
    assert Dy.shape == (Ny-1,Nx),"请检查Dy的形状"
    coeff[AN][:-1,:] +=Dy
    coeff[AS][1:,:] +=Dy

    #----------主项------------------------------------
    coeff[AP] +=coeff[AE]+coeff[AN]+coeff[AW]+coeff[AS]

    #----------------西边界条件--------------------------
    dapW,dbW = bc["left"].coeffs(A=dy,cd=0.5*dx[0],Gamma=Gamma)
    coeff[AP][:,0] +=dapW
    coeff[b][:,0]+=dbW

    #--------------东边界条件-------------------------------
    dapE,dbE = bc['right'].coeffs(A=dy,cd=0.5*dx[-1],Gamma=Gamma)
    coeff[AP][:,-1] += dapE
    coeff[b][:,-1] += dbE

    #-----------------南方向边界条件-----------------------------
    dapS,dbS = bc['bottom'].coeffs(A=dx,cd=0.5*dy[0],Gamma=Gamma)
    coeff[AP][0,:] +=dapS
    coeff[b][0,:] +=dbS

    #-----------北方向边界条件------------------------------------
    dapN,dbN = bc['top'].coeffs(A=dx,cd=0.5*dy[-1],Gamma=Gamma)
    coeff[AP][-1,:] += dapN
    coeff[b][-1,:] += dbN

    return coeff

