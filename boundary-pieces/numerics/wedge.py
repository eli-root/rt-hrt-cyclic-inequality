"""Five-fold symmetric cuts of a disc: edge curve (r, phi(r), T(r)) and its rotations."""
import numpy as np
from surf import *

class Cut:
    """phi, T: polynomial coefficients in r on [0,1].  Outer edge: unit circle at time T(1)+o(f), where
    o = c(cos nf - 1)+s sin nf and f is the angle from the end of an edge."""
    def __init__(s,phi=(0,),T=(0,),o=(0.,0.),n=5):
        s.phi=np.array(phi,float); s.T=np.array(T,float); s.o=np.array(o,float); s.n=n
    def tout(s,f): return s.o[0]*(np.cos(s.n*f)-1)+s.o[1]*np.sin(s.n*f)
    def slope(s,N=121):
        """largest |dt|/|dx| over pairs of points of the net: below 1 means all edges are mutually spacelike"""
        P=np.polynomial.Polynomial; r=np.linspace(0,1,N); f=P(s.phi)(r); T=P(s.T)(r); L=[]
        for k in range(s.n):
            a=f+2*np.pi*k/s.n; L.append(np.stack([r*np.cos(a),r*np.sin(a),T],1))
        g=np.linspace(0,2*np.pi,5*N); L.append(np.stack([np.cos(g+f[-1]),np.sin(g+f[-1]),T[-1]+s.tout(g)],1)); B=np.concatenate(L)
        def mx(A):
            d=A[:,None]-B[None]; l=np.hypot(d[...,0],d[...,1]); ok=l>1e-9; return np.max(np.abs(d[...,2][ok])/l[ok])
        return max(mx(L[0]),mx(L[-1][:N+1]))
    def scaled(s,kap):
        f=kap/s.slope(); return Cut(s.phi,s.T*f,s.o*f,s.n)

def region(cut,th,d=None):
    """wedge of angle th between edge 0 and its copy turned by th, in the untwisted picture"""
    if d is None: d=0.35
    x0=np.array([d*np.cos(th/2),d*np.sin(th/2)])
    c0=np.arctan2(-x0[1],-x0[0]); c1=np.arctan2(-x0[1],1-x0[0]); c2=np.arctan2(np.sin(th)-x0[1],np.cos(th)-x0[0])
    c1=c0+(c1-c0)%(2*np.pi); c2=c0+(c2-c0)%(2*np.pi)
    def data(psi):
        p=c0+(psi-c0)%(2*np.pi); u=np.stack([np.cos(p),np.sin(p)]); b=x0@u
        rho=np.log(-b+np.sqrt(b*b+1-d*d)); t=np.zeros_like(p)
        e=np.exp(rho); f=np.mod(np.arctan2(x0[1]+e*u[1],x0[0]+e*u[0]),2*np.pi); arc=(p>c1)&(p<c2)
        if np.any(cut.o): t[arc]=cut.tout(f)[arc] if abs(th*cut.n/(2*np.pi)-round(th*cut.n/(2*np.pi)))<1e-9 else np.nan
        # straight edges: line through 0 with direction (cos b, sin b): distance from x0 along u
        n0=x0[1]; rho=np.where(p<=c1,np.log(np.abs(x0[1]/np.where(np.abs(u[1])<1e-300,1,u[1]))),rho)
        nn=np.array([-np.sin(th),np.cos(th)]); rho=np.where(p>=c2,np.log(np.abs((x0@nn)/(nn@u))),rho)
        return rho,t
    cor=np.array([c0,c1,c2]); o=np.argsort(np.mod(cor,2*np.pi))
    rc=np.log(np.array([d,np.hypot(1-x0[0],x0[1]),np.hypot(np.cos(th)-x0[0],np.sin(th)-x0[1])]))
    return data,cor[o],rc[o],o,x0

def cont(m,prob,verb=False):
    """solve along l: 0 -> 1; the last solution is stretched in time to start the next one"""
    lam=0.0; U=None; step=1.0; cnt=0
    while lam<1:
        l2=min(1.0,lam+step); a,b,q=prob(l2)
        try: U=solve(m,a,b,q,None if U is None else (U[0],U[1]*(l2/lam)),verb=verb); lam=l2; step*=1.5
        except Fail:
            step=min(step,1-lam)/2; cnt+=1
            if cnt>9: raise
    return U

def surface(cut,k=None,th=None,p=4,n=8,sig=0.25,d=None,verb=False,U=None,**mk):
    th=2*np.pi*k/cut.n if th is None else th
    data,cor,rc,o,x0=region(cut,th,d); m=Mesh(cor,p,n,sig,**mk); rho0,t0=data(m.psin); pf=Prof(cut.phi,cut.T,x0)
    ci=[int(np.argmin(np.abs(np.angle(np.exp(1j*(m.psin-c)))))) for c in m.corners]; rho0[ci]=rc; t0[ci]=0
    if U is None: U=cont(m,lambda l:(rho0,l*t0,Prof(cut.phi*min(1,2*l),cut.T*l,x0)),verb)
    else: U=solve(m,rho0,t0,pf,U,verb=verb)
    A,C=area(m,U[0],U[1],pf,rc); Cs=np.zeros(3); Cs[o]=C
    return dict(A=A,C=Cs,m=m,U=U,rc=rc,pf=pf,data=(rho0,t0),th=th)

def disc(cut,p=6,nreg=5,n=6,sig=0.25,**mk):
    if not np.any(cut.o): return -2*np.pi
    m=Mesh([],p,n,sig,nreg=nreg,sym=cut.n,**mk); t0=cut.tout(m.psin); pf=Prof(); R,T=cont(m,lambda l:(0*t0,l*t0,pf)); return cut.n*area(m,R,T,pf)[0]

def Q5(cut,dk={},**k):
    k1=(cut.n-1)//2; s2=surface(cut,k1,**k); s3=surface(cut,k1+1,**k); O=disc(cut,**dk)
    return cut.n*(s3['A']-s2['A'])-O, s2,s3,O
