"""Extremal surfaces in the vacuum of AdS4 as radial graphs over a half sphere.

Bulk metric (dx^2+dy^2+dz^2-dt^2)/z^2.  Surface X = x0 + exp(rho(w)) w, time t(w), w on the
half sphere, latitude alpha (z = exp(rho) sin alpha), longitude psi.  Area density:
  cos(alpha)/sin(alpha)^2 * sqrt(1+|a|^2 - e^{-2rho}|b|^2 - e^{-2rho}(a x b)^2),
a = grad rho, b = grad t on the unit sphere.  Spectral elements, Newton on the exact stationarity
equations (no minimising: the surface is a saddle).  Finite part of the area for the cutoff z > eps.
"""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.sparse.linalg as sla
from numpy.polynomial.legendre import leggauss, Legendre

def gll(p):
    x = np.concatenate([[-1], np.sort(Legendre.basis(p).deriv().roots().real), [1]])
    return x
def lag(x, y):
    """values and derivatives at y of Lagrange basis on nodes x"""
    n=len(x); V=np.ones((len(y),n)); D=np.zeros((len(y),n))
    for j in range(n):
        for k in range(n):
            if k!=j: V[:,j]*=(y-x[k])/(x[j]-x[k])
        for m in range(n):
            if m!=j:
                t=np.ones(len(y))/(x[j]-x[m])
                for k in range(n):
                    if k!=j and k!=m: t=t*(y-x[k])/(x[j]-x[k])
                D[:,j]+=t
    return V,D

class Mesh:
    def __init__(s, corners, p=4, n=8, sig=0.25, amax=1.0, nreg=8, back=2, hmax=9., ha=9., sym=1):
        s.p=p; s.n=n; s.sig=sig; s.back=back; c=np.sort(np.mod(corners,2*np.pi)); s.corners=c
        br=[]; s.reg=[]
        if len(c)==0:
            br=list(np.linspace(0,2*np.pi/sym,nreg+1))
        else:
            for i in range(len(c)):
                a=c[i]; b=c[i+1] if i+1<len(c) else c[0]+2*np.pi
                m=(a+b)/2; h=(b-a)/2
                g=[h*sig**k for k in range(1,n+1)][::-1]
                extra=[h*x for x in (0.5,0.75)] if h>1.0 else ([h*0.55] if h>0.5 else [])
                g=sorted(g+extra)
                br+= [a]+[a+x for x in g]+[m]+[b-x for x in g[::-1]]
            br.append(c[0]+2*np.pi)
        br=[x for a,b in zip(br[:-1],br[1:]) for x in np.linspace(a,b,int(np.ceil((b-a)/hmax-1e-9))+1)[:-1]]+[br[-1]]
        s.pb=np.array(br)
        ab=[0]+[amax*sig**k for k in range(n,0,-1)]+[amax*0.55,amax,np.pi/2]
        
        s.ab0=np.array(ab); ab=[x for a,b in zip(ab[:-1],ab[1:]) for x in np.linspace(a,b,int(np.ceil((b-a)/ha-1e-9))+1)[:-1]]+[ab[-1]]
        s.ab=np.array(ab)
        s.x=gll(p); s.q,s.w=leggauss(p+2); s.V,s.D=lag(s.x,s.q)
        s.ne_psi=len(s.pb)-1; s.ne_a=len(s.ab)-1
        s.Np=s.ne_psi*p; s.Na=s.ne_a*p+1
        def nodes(b): return np.concatenate([b[i]+(b[i+1]-b[i])*(s.x[:-1]+1)/2 for i in range(len(b)-1)])
        s.psin=nodes(s.pb); s.an=np.append(nodes(s.ab),np.pi/2)
        # dof numbering: alpha index 0 = Dirichlet, last = pole (one dof)
        num=-np.ones((s.Np,s.Na),int); num[:,1:s.Na-1]=np.arange(s.Np*(s.Na-2)).reshape(s.Np,s.Na-2)
        num[:,s.Na-1]=s.Np*(s.Na-2); s.num=num; s.nd=s.Np*(s.Na-2)+1
        ie=np.arange(s.ne_psi)[:,None]*p+np.arange(p+1); ie%=s.Np
        ja=np.arange(s.ne_a)[:,None]*p+np.arange(p+1)
        s.I=ie; s.J=ja
        s.hp=np.diff(s.pb); s.ha=np.diff(s.ab)
        s.pq=s.pb[:-1,None]+s.hp[:,None]*(s.q+1)/2; s.aq=s.ab[:-1,None]+s.ha[:,None]*(s.q+1)/2
        Q=len(s.q); n1=p+1
        # element dofs [e_psi,e_a,(i,j)]
        s.ed=num[ie[:,None,:,None],ja[None,:,None,:]].reshape(s.ne_psi*s.ne_a,n1*n1)
        s.B0=np.einsum('qi,rj->qrij',s.V,s.V).reshape(Q*Q,n1*n1)
        s.Bp=np.einsum('qi,rj->qrij',s.D,s.V).reshape(Q*Q,n1*n1)
        s.Ba=np.einsum('qi,rj->qrij',s.V,s.D).reshape(Q*Q,n1*n1)
        E=s.ne_psi*s.ne_a
        s.jp=np.repeat(2/s.hp,s.ne_a)[:,None]; s.ja=np.tile(2/s.ha,s.ne_psi)[:,None]
        AQ=np.broadcast_to(s.aq[None,:,None,:],(s.ne_psi,s.ne_a,Q,Q)).reshape(E,Q*Q)
        PQ=np.broadcast_to(s.pq[:,None,:,None],(s.ne_psi,s.ne_a,Q,Q)).reshape(E,Q*Q)
        WW=np.einsum('q,r->qr',s.w,s.w).reshape(-1)[None]/(s.jp*s.ja)
        s.AQ=AQ; s.PQ=PQ; s.W=WW*np.cos(AQ)/np.sin(AQ)**2; s.sec=1/np.cos(AQ)
        s.E=E; s.Q=Q
    def elem(s,U): return U[s.I[:,None,:,None],s.J[None,:,None,:]].reshape(s.E,-1)

class J2:
    """value, gradient and Hessian in 5 variables, carried through arithmetic"""
    __slots__=('v','g','h')
    def __init__(s,v,g=None,h=None):
        s.v=v; s.g=np.zeros((5,)+v.shape) if g is None else g; s.h=np.zeros((5,5)+v.shape) if h is None else h
    @staticmethod
    def var(v,i): r=J2(v); r.g[i]=1; return r
    def __add__(a,b):
        if isinstance(b,J2): return J2(a.v+b.v,a.g+b.g,a.h+b.h)
        return J2(a.v+b,a.g,a.h)
    __radd__=__add__
    def __neg__(a): return J2(-a.v,-a.g,-a.h)
    def __sub__(a,b): return a+(-b)
    def __mul__(a,b):
        if isinstance(b,J2):
            c=a.g[:,None]*b.g[None]
            return J2(a.v*b.v,a.g*b.v+a.v*b.g,a.h*b.v+a.v*b.h+c+c.swapaxes(0,1))
        return J2(a.v*b,a.g*b,a.h*b)
    __rmul__=__mul__
    def f(a,y,d1,d2):  # function of one variable with given value and derivatives at a.v
        return J2(y,d1*a.g,d1*a.h+d2*a.g[:,None]*a.g[None])

class Prof:
    """twist phi(R) and time T(R), polynomials in R = distance from the centre in the bulk"""
    def __init__(s,phi=(0,),T=(0,),x0=(0.,0.)):
        P=np.polynomial.Polynomial; s.phi=P(phi); s.T=P(T); s.x0=np.array(x0,float)
        s.dphi=[s.phi.deriv(k) for k in (1,2,3)]; s.dT=[s.T.deriv(k) for k in (1,2,3)]

def dens(m,R,T,pf,order=2,bdry=None):
    """P = det of the induced metric / (sphere element * exp(4 rho)), with derivatives in (rho,a1,a2,b1,b2).
    Surface point: X' = x0+exp(rho) w, turned by phi(|X'|) about the z axis, at time T(|X'|)+tau."""
    if bdry is None:
        r=R@m.B0.T; a1=(R@m.Ba.T)*m.ja; a2=(R@m.Bp.T)*m.jp*m.sec
        b1=(T@m.Ba.T)*m.ja; b2=(T@m.Bp.T)*m.jp*m.sec; al,ps=m.AQ,m.PQ
    else: r,a1,a2,b1,b2,al,ps=bdry
    if order==0: mk=lambda v,i:v
    else: mk=J2.var
    r,a1,a2,b1,b2=[mk(v,i) for i,v in enumerate((r,a1,a2,b1,b2))]
    ca,sa,cp,sp_=np.cos(al),np.sin(al),np.cos(ps),np.sin(ps); x0,y0=pf.x0
    # frame: w=(ca cp,ca sp,sa), e1=d/dalpha=(-sa cp,-sa sp,ca), e2=(-sp,cp,0)
    if order==0: q=np.exp(-r); 
    else: e=np.exp(-r.v); q=r.f(e,-e,e)
    # everything scaled by exp(-rho): Y=X' e^{-rho}
    w0=ca*(cp*x0+sp_*y0); e10=-sa*(cp*x0+sp_*y0); e20=-sp_*x0+cp*y0; n0=x0*x0+y0*y0
    Yw=q*w0+1.0; Y1=q*e10; Y2=q*e20                  # components of Y along w,e1,e2
    Y=q*q*n0+q*(2*w0)+1.0                            # |Y|^2
    # R=|X'|
    def comp(z,fs):   # functions of z=|X'|^2 with derivative list handled below
        pass
    if order==0:
        Z=Y/(q*q); Rr=np.sqrt(Z); f1=pf.dphi[0](Rr); g1=pf.dT[0](Rr); iY=1/np.sqrt(Y)
    else:
        iq2=q.f(1/q.v**2,-2/q.v**3,6/q.v**4); Z=Y*iq2; sq=np.sqrt(Z.v); Rr=Z.f(sq,0.5/sq,-0.25/sq**3)
        f1=Rr.f(pf.dphi[0](Rr.v),pf.dphi[1](Rr.v),pf.dphi[2](Rr.v)); g1=Rr.f(pf.dT[0](Rr.v),pf.dT[1](Rr.v),pf.dT[2](Rr.v))
        sy=np.sqrt(Y.v); iY=Y.f(1/sy,-0.5/sy**3,0.75/sy**5)
    # u_i=e^{-rho} dX'_i = a_i w + e_i ; dR_i e^{-rho} = u_i.Y/|Y|
    d1=(a1*Yw+Y1)*iY; d2=(a2*Yw+Y2)*iY
    # s_i=(z x X').u_i  (not scaled by e^{-rho}); zxX' = zx x0 + e^rho zxw ; zxw = ca e2
    zx_w=ca*(-y0*cp+x0*sp_); zx_1=-sa*(-y0*cp+x0*sp_); zx_2=y0*sp_+x0*cp
    if order==0: er=np.exp(r)
    else: ee=np.exp(r.v); er=r.f(ee,ee,ee)
    s1=a1*zx_w+zx_1; s2=a2*zx_w+zx_2+er*ca
    # r'^2 = x'^2+y'^2
    rp2=er*er*(ca*ca)+er*(2*w0)+n0
    c1=q*b1+g1*d1; c2=q*b2+g1*d2
    k=f1*f1*rp2
    G11=a1*a1+1.0+2.0*(f1*(d1*s1))+k*(d1*d1)-c1*c1
    G22=a2*a2+1.0+2.0*(f1*(d2*s2))+k*(d2*d2)-c2*c2
    G12=a1*a2+f1*(d1*s2+d2*s1)+k*(d1*d2)-c1*c2
    P=G11*G22-G12*G12
    if order==0: return P,None
    return P.v,P.g,P.h

# ---- compiled version of dens(order=2): same formulas, 21-number second-order Taylor arithmetic
_IJ=[(i,j) for i in range(5) for j in range(i,5)]
_I=np.array([a for a,b in _IJ]); _J=np.array([b for a,b in _IJ])
@nb.njit(cache=True,fastmath=True,inline='always',error_model='numpy')
def _mul(a,b,o):
    av=a[0]; bv=b[0]
    for k in range(15):
        i=_I[k]+1; j=_J[k]+1; o[6+k]=a[6+k]*bv+av*b[6+k]+a[i]*b[j]+a[j]*b[i]
    for i in range(1,6): o[i]=a[i]*bv+av*b[i]
    o[0]=av*bv
@nb.njit(cache=True,fastmath=True,inline='always',error_model='numpy')
def _fun(a,y,d1,d2,o):
    for k in range(15): o[6+k]=d1*a[6+k]+d2*a[_I[k]+1]*a[_J[k]+1]
    for i in range(1,6): o[i]=d1*a[i]
    o[0]=y
@nb.njit(cache=True,fastmath=True,error_model='numpy')
def _pol(c,x):
    s=0.0
    for k in range(len(c)-1,-1,-1): s=s*x+c[k]
    return s
@nb.njit(cache=True,fastmath=True,error_model='numpy')
def _kern(U,al,ps,x0,y0,F1,F2,F3,T1,T2,T3,out):
    N=al.shape[0]; Zs=np.zeros((24,21))
    r,a1,a2,b1,b2,q,Yw,Y1,Y2,Y,Z,R,f1,g1,iY,d1,d2,s1,s2,rp,c1,c2,t,u=[Zs[i] for i in range(24)]
    W=np.zeros((12,21)); v5=(r,a1,a2,b1,b2); w=[W[i] for i in range(12)]
    for n in range(N):
        for i in range(5):
            v5[i][:]=0; v5[i][0]=U[i,n]; v5[i][1+i]=1
        ca=np.cos(al[n]); sa=np.sin(al[n]); cp=np.cos(ps[n]); sp_=np.sin(ps[n])
        w0=ca*(cp*x0+sp_*y0); e10=-sa*(cp*x0+sp_*y0); e20=-sp_*x0+cp*y0; n0=x0*x0+y0*y0
        e=np.exp(-r[0]); _fun(r,e,-e,e,q)
        Yw[:]=w0*q; Yw[0]+=1; Y1[:]=e10*q; Y2[:]=e20*q
        _mul(q,q,t); Y[:]=n0*t+2*w0*q; Y[0]+=1
        _fun(q,1/q[0]**2,-2/q[0]**3,6/q[0]**4,t); _mul(Y,t,Z); sq=np.sqrt(Z[0]); _fun(Z,sq,0.5/sq,-0.25/sq**3,R)
        _fun(R,_pol(F1,sq),_pol(F2,sq),_pol(F3,sq),f1); _fun(R,_pol(T1,sq),_pol(T2,sq),_pol(T3,sq),g1)
        sy=np.sqrt(Y[0]); _fun(Y,1/sy,-0.5/sy**3,0.75/sy**5,iY)
        _mul(a1,Yw,t); t+=Y1; _mul(t,iY,d1); _mul(a2,Yw,t); t+=Y2; _mul(t,iY,d2)
        zw=ca*(-y0*cp+x0*sp_); z1=-sa*(-y0*cp+x0*sp_); z2=y0*sp_+x0*cp
        e=1/e; _fun(r,e,e,e,u)                         # u = exp(rho)
        s1[:]=zw*a1; s1[0]+=z1; s2[:]=zw*a2+ca*u; s2[0]+=z2
        _mul(u,u,t); rp[:]=ca*ca*t+2*w0*u; rp[0]+=n0
        _mul(q,b1,c1); _mul(g1,d1,t); c1+=t; _mul(q,b2,c2); _mul(g1,d2,t); c2+=t
        k=w[0]; _mul(f1,f1,t); _mul(t,rp,k)
        G=w[1]; _mul(a1,a1,G); G[0]+=1; _mul(d1,s1,t); _mul(f1,t,u); G+=2*u; _mul(d1,d1,t); _mul(k,t,u); G+=u; _mul(c1,c1,t); G-=t
        H=w[2]; _mul(a2,a2,H); H[0]+=1; _mul(d2,s2,t); _mul(f1,t,u); H+=2*u; _mul(d2,d2,t); _mul(k,t,u); H+=u; _mul(c2,c2,t); H-=t
        M=w[3]; _mul(a1,a2,M); _mul(d1,s2,t); _mul(d2,s1,u); t+=u; _mul(f1,t,u); M+=u; _mul(d1,d2,t); _mul(k,t,u); M+=u; _mul(c1,c2,t); M-=t
        _mul(G,H,t); _mul(M,M,u); t-=u
        out[:,n]=t
def dens2(m,R,T,pf):
    r=R@m.B0.T; a1=(R@m.Ba.T)*m.ja; a2=(R@m.Bp.T)*m.jp*m.sec; b1=(T@m.Ba.T)*m.ja; b2=(T@m.Bp.T)*m.jp*m.sec
    U=np.stack([x.ravel() for x in (r,a1,a2,b1,b2)]); out=np.empty((21,U.shape[1])); c=lambda p:np.asarray(p.coef,float)
    _kern(U,m.AQ.ravel(),m.PQ.ravel(),pf.x0[0],pf.x0[1],*[c(p) for p in pf.dphi],*[c(p) for p in pf.dT],out)
    H=np.empty((5,5)+r.shape); out=out.reshape((21,)+r.shape)
    for k,(i,j) in enumerate(_IJ): H[i,j]=out[6+k]; H[j,i]=out[6+k]
    return out[0],out[1:6],H

class Fail(Exception): pass

def solve(m,rho0,t0,pf,U=None,tol=1e-9,itmax=30,verb=False):
    """rho0,t0 boundary data at m.psin. returns nodal rho,t arrays [Np,Na]"""
    n1=(m.p+1)**2
    if U is None:
        k=np.exp(-np.abs(np.fft.fftfreq(m.Np)*0)) # placeholder
        # initial guess: blend boundary values to their mean on the way to the pole
        w=np.cos(m.an)[None]**2; rb=np.log(np.mean(np.exp(rho0)))
        R=rho0[:,None]*w+rb*(1-w); T=t0[:,None]*w+np.mean(t0)*(1-w)
    else: R,T=U[0].copy(),U[1].copy()
    R[:,0]=rho0; T[:,0]=t0
    ed=np.concatenate([m.ed,np.where(m.ed>=0,m.ed+m.nd,-1)],axis=1)
    N=2*m.nd; ii=np.repeat(ed,2*n1,axis=1).ravel(); jj=np.tile(ed,(1,2*n1)).ravel(); ok=(ii>=0)&(jj>=0)
    e1=ed.ravel(); ok1=e1>=0
    Z=np.zeros_like
    def resid(R,T,need):
        out=dens2(m,m.elem(R),m.elem(T),pf)
        P,g,H=out
        if not (np.all(np.isfinite(P)) and np.all(P>1e-12)): return None
        s=np.sqrt(P); G=g/(2*s)*m.W
        Br=[m.B0,m.Ba,m.Bp]; fac=[1.0,m.ja,m.jp*m.sec]
        gr=sum((G[k]*fac[k])@Br[k] for k in range(3)); gt=sum((G[k+2]*fac[k])@Br[k] for k in (1,2))
        r=np.bincount(e1[ok1],np.concatenate([gr,gt],axis=1).ravel()[ok1],minlength=N)
        if not need: return r
        HH=(H/(2*s)-g[:,None]*g[None]/(4*s*P))*m.W
        ke=np.zeros((m.E,2*n1,2*n1)); vr=[(0,0),(1,1),(2,2),(3,1),(4,2)]
        def blk(ivs,jvs):
            tot=0
            for i,ki in ivs:
                M=0
                for j,kj in jvs:
                    M=M+(HH[i,j]*fac[ki]*fac[kj])[:,:,None]*Br[kj][None]
                tot=tot+np.einsum('qa,eqb->eab',Br[ki],M,optimize=True)
            return tot
        ke[:,:n1,:n1]=blk(vr[:3],vr[:3]); x=blk(vr[:3],vr[3:]); ke[:,:n1,n1:]=x; ke[:,n1:,:n1]=x.transpose(0,2,1)
        ke[:,n1:,n1:]=blk(vr[3:],vr[3:])
        K=sp.csc_matrix((ke.ravel()[ok],(ii[ok],jj[ok])),shape=(N,N))
        return r,K
    def put(d):
        dR=np.zeros_like(R); dT=np.zeros_like(T); q=m.num>=0
        dR[q]=d[m.num[q]]; dT[q]=d[m.num[q]+m.nd]; return dR,dT
    last=None
    for it in range(itmax):
        o=resid(R,T,True)
        if o is None: raise Fail('not spacelike')
        r,K=o
        lu=sla.splu(K,permc_spec='COLAMD' if N<3000 else 'MMD_AT_PLUS_A',options=dict(SymmetricMode=True),diag_pivot_thresh=0.01)
        d=-lu.solve(r); d-=lu.solve(K@d+r)
        dR,dT=put(d); st=np.max(np.abs(d)); lam=1.0
        while True:
            rr=resid(R+lam*dR,T+lam*dT,False)
            if rr is not None:
                d2=lu.solve(rr)
                if np.max(np.abs(d2))<(1-0.3*lam)*st+1e-11: break
            lam/=2
            if lam<1e-3: raise Fail('no descent, step %.2e'%st)
        R=R+lam*dR; T=T+lam*dT
        if verb: print('   it',it,'step %.2e lam %.3f'%(st,lam))
        if lam==1.0 and np.max(np.abs(d2))<tol: return R,T
    raise Fail('not converged')

def area(m,R,T,pf,rhoc=None,detail=False):
    """finite part for the cutoff z>eps: Area = L/eps + C log(1/eps) + A.  Returns A, C per corner"""
    P,_=dens(m,m.elem(R),m.elem(T),pf,0); F=np.sqrt(P).reshape(m.ne_psi,m.ne_a,m.Q,m.Q)
    r0=R[m.I,0]; t0=T[m.I,0]
    rr=r0@m.V.T; dr=(r0@m.D.T)*(2/m.hp)[:,None]; dt=(t0@m.D.T)*(2/m.hp)[:,None]
    F0=np.sqrt(dens(m,None,None,pf,0,(rr,0*rr,dr,0*rr,dt,0*rr,m.pq))[0])
    W=m.W.reshape(F.shape); I=np.einsum('eaqr,eaqr->ea',W,F-F0[:,None,:,None])  # per element
    base=-np.sum(F0*m.w*m.hp[:,None]/2)
    if len(m.corners)==0: return base+I.sum(), np.zeros(0)
    # Corner logs.  box_j(c) = {alpha < alpha_j, psi within the j-th graded layer of corner c}.
    # Sum outside box_J, add C log(alpha_J), subtract the scale invariant part D of {alpha<alpha_J}
    # outside the box; what is left is the finite part for a cut at constant alpha.
    n=m.n; nc=len(m.corners); aL=m.ab0[1:n+1][::-1]      # aL[j-1] = amax*sig^j
    ja=lambda j:int(np.argmin(np.abs(m.ab-aL[j-1])))                                   # number of alpha elements below aL[j-1]
    mid=(m.pb[1:]+m.pb[:-1])/2
    rel=np.angle(np.exp(1j*(mid[:,None]-m.corners[None]))); own=np.argmin(np.abs(rel),1)
    Cc=np.zeros(nc); I0=0; hist=[]
    for c in range(nc):
        cc=np.mod(m.corners,2*np.pi); nx=(cc[(c+1)%nc]-cc[c])%(2*np.pi); pv=(cc[c]-cc[c-1])%(2*np.pi)
        if nc==1: nx=pv=2*np.pi
        r=rel[:,c]; mine=own==c; hr,hl=nx/2,pv/2
        inside=lambda j:mine&(r<hr*m.sig**j)&(r>-hl*m.sig**j)
        tot=I[mine].sum(); box=np.array([I[inside(j)][:,:ja(j)].sum() for j in range(1,n+1)])
        strip=np.array([I[mine][:,:ja(j)].sum() for j in range(1,n+1)])
        D=strip-box; D=(D[1:]-m.sig*D[:-1])/(1-m.sig)
        out=tot-box; Cs=(out[1:]-out[:-1])/np.log(1/m.sig)
        J=n-m.back     # box index used
        Cc[c]=Cs[J-2]; val=out[J-1]+Cc[c]*np.log(aL[J-1])-D[J-2]; I0+=val
        hist.append([out[j-1]+Cs[max(j-2,0)]*np.log(aL[j-1])-D[max(j-2,0)] for j in range(2,n+1)])
    A=base+I0+(Cc*rhoc).sum()
    if detail: return A,Cc,np.array(hist)
    return A,Cc
