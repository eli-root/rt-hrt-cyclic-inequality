"""For which regions is the 'best slice' free of charge?  Look for a conformal Killing field Z of the boundary
(10 numbers) that crosses the whole edge of the region outward and spacelike.  In the normal plane of the edge this
is Z.(n+u)>0 and Z.(n-u)>0 (n outward, u timelike unit normals), so it is a linear program."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from scipy.optimize import linprog
from star import curve
eta=np.diag([1.,1.,-1.])
def fields(x):            # x [N,3] -> [10,N,3]
    F=[np.tile(v,(len(x),1)) for v in np.eye(3)]
    r=np.zeros_like(x); r[:,0]=-x[:,1]; r[:,1]=x[:,0]; F.append(r)
    for i in (0,1): r=np.zeros_like(x); r[:,i]=x[:,2]; r[:,2]=x[:,i]; F.append(r)
    F.append(x.copy()); x2=np.einsum('ni,ij,nj->n',x,eta,x)
    for i in range(3): F.append(2*(x@eta[i])[:,None]*x-x2[:,None]*np.eye(3)[i])
    return np.array(F)
def normals(L):
    X=[];K=[]
    for C in L:
        t=C[1:]-C[:-1]; e=(C[1:]+C[:-1])/2; t=t/np.sqrt(np.einsum('ni,ij,nj->n',t,eta,t))[:,None]
        n0=np.stack([t[:,1],-t[:,0],0*t[:,0]],1); n0/=np.hypot(n0[:,0],n0[:,1])[:,None]     # outward (edge runs counterclockwise)
        u=np.tile([0.,0.,1.],(len(t),1)); u=u-np.einsum('ni,ij,nj->n',u,eta,t)[:,None]*t; u/=np.sqrt(-np.einsum('ni,ij,nj->n',u,eta,u))[:,None]
        X+=[e,e]; K+=[n0+u,n0-u]
    return np.concatenate(X),np.concatenate(K)
def contract(L):
    X,K=normals(L); A=np.einsum('ani,ij,nj->na',fields(X),eta,K)
    r=linprog(np.r_[np.zeros(10),-1],A_ub=np.c_[-A,np.ones(len(A))],b_ub=np.zeros(len(A)),bounds=[(-1,1)]*10+[(None,None)])
    return -r.fun,r.x[:10]
if __name__=='__main__':
    import scan; from wedge import Cut
    print('flat pair %.4f triple %.4f disc %.4f'%tuple(contract(curve(Cut(),k))[0] for k in (2,3,5)))
    for nm,o,n in (('sin wave',(0,1),5),('cos wave',(1,0),5)):
        for s in (.5,.8,.95): c=Cut(o=o).scaled(s); print(nm,s,'pair %.4f disc %.4f'%(contract(curve(c,2))[0],contract(curve(c,5))[0]))
    n=0
    for s in range(60):
        c=scan.cut(s); a,b=contract(curve(c,2))[0],contract(curve(c,5))[0]; ok=a>1e-4 and b>1e-4; n+=ok; print(s,'pair %.4f disc %.4f'%(a,b),'covered' if ok else '-',flush=True)
    print('covered',n,'of 60')
