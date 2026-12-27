"""Second area formula: raw area of the part z > eps, no counterterms and no logarithms removed.
5[A3(eps)-A2(eps)] - A_O(eps) must tend to the Q of the finite-part formula."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from wedge import *
def raw(m,R,T,pf,epss):
    out=[]
    Rp=np.einsum('qi,eia->eqa',m.V,R[m.I]); Tp=np.einsum('qi,eia->eqa',m.V,T[m.I])        # on psi Gauss lines
    dRp=np.einsum('qi,eia->eqa',m.D,R[m.I])*(2/m.hp)[:,None,None]; dTp=np.einsum('qi,eia->eqa',m.D,T[m.I])*(2/m.hp)[:,None,None]
    sh=(-1,m.Na); Rp,Tp,dRp,dTp=[x.reshape(sh) for x in (Rp,Tp,dRp,dTp)]; ps=m.pq.reshape(-1); wp=(m.w*m.hp[:,None]/2).reshape(-1)
    def ev(X,al,der=False):          # value at latitude al (array over lines)
        e=np.clip(np.searchsorted(m.ab,al,side='right')-1,0,m.ne_a-1); xi=2*(al-m.ab[e])/m.ha[e]-1
        V,D=lag(m.x,xi); N=np.take_along_axis(X,m.J[e],1); 
        return (N*V).sum(1) if not der else (N*D).sum(1)*2/m.ha[e]
    gx,gw=leggauss(m.p+4); L=np.arange(len(ps))
    for eps in epss:
        lo=np.full(len(ps),1e-14); hi=np.full(len(ps),1.2)
        for _ in range(60):
            mid=(lo+hi)/2; up=np.exp(ev(Rp,mid))*np.sin(mid)>eps; hi=np.where(up,mid,hi); lo=np.where(up,lo,mid)
        a0=(lo+hi)/2; tot=0
        for e in range(m.ne_a):
            a=np.maximum(a0,m.ab[e]); b=np.maximum(a,m.ab[e+1]); h=(b-a)/2
            if not np.any(h>0): continue
            nsub=3                                    # sub-intervals, the integrand is ~1/alpha^2
            r=np.where(h>0,(b/np.maximum(a,1e-300))**(1/nsub),1.0)
            for j in range(nsub):
                aa=a*r**j; bb=a*r**(j+1); hh=np.where(h>0,(bb-aa)/2,0)
                for x,w in zip(gx,gw):
                    al=np.where(h>0,(aa+bb)/2+hh*x,0.5); s=1/np.cos(al)
                    P=dens(m,None,None,pf,0,(ev(Rp,al),ev(Rp,al,True),ev(dRp,al)*s,ev(Tp,al,True),ev(dTp,al)*s,al,ps))[0]
                    tot+=np.sum(wp*w*hh*np.sqrt(np.maximum(P,0))*np.cos(al)/np.sin(al)**2)
        out.append(tot)
    return np.array(out)
def length(m,R,T,pf):
    r0=R[m.I,0]; t0=T[m.I,0]; rr=r0@m.V.T; j=(2/m.hp)[:,None]; dr=(r0@m.D.T)*j; dt=(t0@m.D.T)*j
    P=dens(m,None,None,pf,0,(rr,0*rr,dr,0*rr,dt,0*rr,m.pq))[0]; return np.sum(np.sqrt(P)*np.exp(rr)*m.w*m.hp[:,None]/2)
def disc_surface(cut,p=6,nreg=6,n=6,sig=.25):
    m=Mesh([],p,n,sig,nreg=nreg,sym=cut.n); t0=cut.tout(m.psin); pf=Prof(); return m,*cont(m,lambda l:(0*t0,l*t0,pf)),pf
def Qraw(cut,s2,s3,epss=(1e-2,3e-3,1e-3)):
    a2,a3=[raw(s['m'],*s['U'],s['pf'],epss) for s in (s2,s3)]; OS=disc_surface(cut); O=cut.n*raw(*OS,epss)
    dl=cut.n*(length(s3['m'],s3['U'][0],s3['U'][1],s3['pf'])-length(s2['m'],s2['U'][0],s2['U'][1],s2['pf']))-cut.n*length(*OS)
    return cut.n*(a3-a2)-O-dl/np.array(epss)     # dl is zero for exact edges, interpolation error of the edge here
