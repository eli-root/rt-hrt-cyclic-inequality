"""Scan B, size fixed in advance: 4 workers x 20 steps of random downhill search on Q, slopes capped at 0.95.
Worker w starts from scan-A seed or named start.  usage: descend.py worker outfile"""
import sys,time,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from direct import *; import scan
w=int(sys.argv[1]); f=sys.argv[2]; g=np.random.default_rng(1000+w)
def flat(p):                       # keep the edges within about 40 degrees of radial at the circle, where the grid is good
    p=np.array(p,float); s=np.dot(np.arange(6),p); t=np.clip(s,-.8,.8); p[5]+=(t-s)/5*2; p[4]-=(t-s)/4; return p
def pad(c): return Cut(flat(np.pad(c.phi,(0,6-len(c.phi)))),np.pad(c.T,(0,6-len(c.T))),c.o)
start=[pad(scan.cut(int(os.environ.get('S0','32')))),pad(scan.cut(int(os.environ.get('S1','17')))),pad(Cut(o=(0,1)).scaled(.93)),pad(scan.cut(int(os.environ.get('S0','32'))))][w]
def ev(c):
    try: q=Q5(c,p=4,n=7)
    except Fail: return 99,9
    return Qraw(c,q[1],q[2],(1e-2,))[0],np.max(np.abs(q[1]['C']-q[2]['C']))
best=ev(start); cur=start; amp=.35
open(f,'a').write('w%d start Q %.4f mism %.1e slope %.3f\n'%(w,*best,cur.slope()))
for it in range(20):
    sT=np.max(np.abs(np.append(cur.T,cur.o)))+1e-9
    dphi=np.zeros(6); dphi[2:5]=g.normal(size=3)*amp*np.array([1.2,1.2,.8]); dphi=flat(dphi); dT=np.zeros(6)
    for c,b in zip(g.normal(size=4)*[1,.6,.8,.5],scan.SH): dT[:len(b)]+=c*amp*.15*np.array(b)
    c=Cut(cur.phi+dphi,cur.T+dT,cur.o+g.normal(size=2)*amp*.12); s=c.slope()
    if s>.95: c=c.scaled(.95)
    q=ev(c); ok=q[0]<best[0] and q[1]<.05
    open(f,'a').write('w%d it%d Q %.4f mism %.1e slope %.3f %s\n'%(w,it,*q,c.slope(),'*' if ok else ''))
    if ok: best,cur=q,c; amp*=1.15; open(f+'.best%d'%w,'w').write(json.dumps(dict(Q=q[0],phi=list(c.phi),T=list(c.T),o=list(c.o))))
    else: amp*=.88
