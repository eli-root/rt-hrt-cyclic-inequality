"""Recompute the cuts of the downhill search (descend.py) whose coarse value was below 1.667, on finer grids.
usage: recompute_low.py ITERATION(-1 = start of search 2) p n sig hmax"""
import sys,json,time,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from direct import *; import scan
want=int(sys.argv[1]); p,n,sig,h=int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5])
def flat(p):
    p=np.array(p,float); s=np.dot(np.arange(6),p); t=np.clip(s,-.8,.8); p[5]+=(t-s)/5*2; p[4]-=(t-s)/4; return p
def pad(c): return Cut(flat(np.pad(c.phi,(0,6-len(c.phi)))),np.pad(c.T,(0,6-len(c.T))),c.o)
g=np.random.default_rng(1002); c=cur=pad(Cut(o=(0,1)).scaled(.93)); amp=.35
acc=[int(l.split()[1][2:]) for l in open(sys.argv[6]) if l.startswith('w2 it') and l.rstrip().endswith('*')]
for it in range(want+1):
    dphi=np.zeros(6); dphi[2:5]=g.normal(size=3)*amp*np.array([1.2,1.2,.8]); dphi=flat(dphi); dT=np.zeros(6)
    for x,b in zip(g.normal(size=4)*[1,.6,.8,.5],scan.SH): dT[:len(b)]+=x*amp*.15*np.array(b)
    c=Cut(cur.phi+dphi,cur.T+dT,cur.o+g.normal(size=2)*amp*.12); s=c.slope()
    if s>.95: c=c.scaled(.95)
    if it in acc: cur=c; amp*=1.15
    else: amp*=.88
t=time.time()
try:
    q=Q5(c,p=p,n=n,sig=sig,hmax=h); print('it',want,'slope %.3f'%c.slope(),'p%d n%d sig%.2f hmax%.2f'%(p,n,sig,h),'raw Q',Qraw(c,q[1],q[2],(1e-2,3e-3)),'mism %.1e'%np.max(np.abs(q[1]['C']-q[2]['C'])),'%.0fs'%(time.time()-t),flush=True)
except Fail as e: print('it',want,'slope %.3f'%c.slope(),p,n,h,'FAIL',e,'%.0fs'%(time.time()-t),flush=True)
