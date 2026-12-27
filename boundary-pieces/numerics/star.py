"""Is a region causally star-shaped?  Largest over p of the least margin
 g = (1-a^2)(1-c^2) - (cos b - a c)^2  over the edge (a = edge slope, c = slope of the sight line, b = angle in the plane),
together with outward crossing.  g>0 everywhere means the cone over the extremal surface is a slice on which it is least."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import minimize
def curve(cut,k,N=160):
    P=np.polynomial.Polynomial; r=np.linspace(0,1,N); f=P(cut.phi); T=P(cut.T); L=[]
    th=2*np.pi*k/cut.n
    def edge(r,o): a=f(r)+o; return np.stack([r*np.cos(a),r*np.sin(a),T(r)],1)
    g=np.linspace(0,th,N); a=f(1.)+g
    arc=np.stack([np.cos(a),np.sin(a),T(1.)+cut.tout(g)],1)
    return ([edge(r,0),arc,edge(r[::-1],th)] if k<cut.n else [arc])
def margin(L,p):
    m=9
    for C in L:
        t=C[1:]-C[:-1]; t=t/np.hypot(t[:,0],t[:,1])[:,None]; w=(C[1:]+C[:-1])/2-p; w=w/np.maximum(np.hypot(w[:,0],w[:,1]),1e-12)[:,None]
        a=t[:,2]; c=w[:,2]; cb=t[:,0]*w[:,0]+t[:,1]*w[:,1]; s=w[:,0]*t[:,1]-w[:,1]*t[:,0]
        g=(1-a*a)*(1-c*c)-(cb-a*c)**2; m=min(m,np.min(np.where((s>0)&(np.abs(c)<1),g,-1+s-np.maximum(np.abs(c)-1,0))))
    return m
def star(cut,k):
    L=curve(cut,k); f=np.polynomial.Polynomial(cut.phi)(np.linspace(0,1,50)).mean()+np.pi*k/cut.n; best=(-9,None)
    for d in (.2,.45,.7):
        for da in (-.5,0,.5):
            for t in (-.2,0,.2):
                p0=np.array([d*np.cos(f+da),d*np.sin(f+da),t]) if k<cut.n else np.array([.1*da,.1*(d-.45),t])
                o=minimize(lambda p:-margin(L,p),p0,method='Nelder-Mead',options=dict(maxiter=150))
                if -o.fun>best[0]: best=(-o.fun,o.x)
    return best
if __name__=='__main__':
    import scan
    from wedge import Cut
    print('flat',star(Cut(),2),star(Cut(),5)); n=0
    for s in range(60):
        c=scan.cut(s); a,b=star(c,2)[0],star(c,5)[0]; n+=(a>0 and b>0); print(s,'pair %.3f disc %.3f'%(a,b),'covered' if a>0 and b>0 else '-',flush=True)
    print('covered',n,'of 60')
