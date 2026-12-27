"""Controls. (1) m=3 is monogamy, must be >= 0. (2) planted wrong case: M3 pushed off the extremal surface by a time bump;
Q goes down, and the stationarity test (size of the first Newton step) must flag it."""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from direct import *
def newton_step(s):
    """largest change one Newton step makes to (rho,t)"""
    m,U=s['m'],s['U']; r0,t0=s['data']; V=solve(m,r0,t0,s['pf'],U,itmax=30); return max(np.max(np.abs(V[0]-U[0])),np.max(np.abs(V[1]-U[1])))
w=sys.argv[1]
if w=='m3':
    for nm,o in (('sin',(0,1)),('cos',(1,0))):
        c=Cut(o=o,n=3).scaled(.9); q=Q5(c,p=4,n=7); print('monogamy m=3',nm,'slope .9 raw Q',Qraw(c,q[1],q[2],(1e-2,3e-3)),flush=True)
    c=Cut([0,0,.6],[0,0,16,-32,16],n=3).scaled(.8); q=Q5(c,p=4,n=7); print('monogamy m=3 twist+bump slope .8 raw Q',Qraw(c,q[1],q[2],(1e-2,3e-3)),flush=True)
else:
    c=Cut([0,0,.6,-.3],[0,0,16,-32,16],(.1,.2)).scaled(.8); q=Q5(c,p=4,n=7); s3=q[2]; m=s3['m']
    print('honest: raw Q',Qraw(c,q[1],s3,(1e-2,)),'stationarity %.1e'%newton_step(s3),flush=True)
    for a in (.1,.3,.5):
        b=dict(s3); T=s3['U'][1]+a*np.sin(m.an)[None]**4; b['U']=(s3['U'][0],T)
        try: st='%.1e'%newton_step(b)
        except Fail as e: st='solver: '+str(e)
        print('planted time bump %.1f: raw Q'%a,Qraw(c,q[1],b,(1e-2,)),'stationarity',st,flush=True)
