"""Conformally star-shaped: is there a sink p and a source p' on the boundary (spacelike to each other) whose dilation field
crosses the edge outward and spacelike?  Largest margin over (p,p'), 6 numbers.  p' = infinity is the plain star-shaped case."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
from star import curve
from contract import normals,eta
def field(x,p,q):
    """conformal Killing field vanishing at p and at q' (image of q under inversion about p, q=0 is infinity), pointing away from p"""
    y=x-p; return y-( 2*(y@eta@q)[:,None]*y-np.einsum('ni,ij,nj->n',y,eta,y)[:,None]*q )
def margin(X,K,v):
    F=field(X,v[:3],v[3:]); s=np.einsum('ni,ij,nj->n',F,eta,K); return np.min(s/np.linalg.norm(F,axis=1))
def best(L,n=6,seed=0,plain=False):
    X,K=normals([c[::2] for c in L]); g=np.random.default_rng(seed); C=X.mean(0); b=(-9,None)
    for i in range(n):
        v0=np.r_[C+g.normal(size=3)*[.2,.2,.05],g.normal(size=3)*[.3,.3,.1]*(0 if plain or i==0 else 1)]
        f=(lambda v:-margin(X,K,np.r_[v,0,0,0])) if plain else (lambda v:-margin(X,K,v))
        o=minimize(f,v0[:3] if plain else v0,method='Nelder-Mead',options=dict(maxiter=500 if plain else 1200,xatol=1e-4,fatol=1e-5))
        if -o.fun>b[0]: b=(-o.fun,o.x)
    return b
if __name__=='__main__':
    import scan; from wedge import Cut
    a,b=int(sys.argv[1]),int(sys.argv[2]); scan.KINK=not (len(sys.argv)>3 and sys.argv[3]=='smooth')
    from contract import contract
    if a==0: print('flat: pair %.3f triple %.3f disc %.3f'%tuple(best(curve(Cut(),k))[0] for k in (2,3,5)),flush=True)
    for s in range(a,60,b):
        c=scan.cut(s); r=[best(curve(c,k),n=4)[0] for k in (2,3,5)]
        print(s,'pair %.3f triple %.3f disc %.3f'%tuple(r),'all' if min(r)>1e-3 else '-','outputs contracting' if min(contract(curve(c,k))[0] for k in (2,5))>1e-4 else 'outputs not contracting','max slope %.3f T1(0) %.2e'%(c.slope(),c.T[1]),flush=True)
