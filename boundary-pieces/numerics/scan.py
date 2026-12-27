"""Scan A, size fixed in advance: 60 random five-fold symmetric cuts (seeds 0..59), slopes 0.7-0.97.
usage: scan.py part nparts outfile"""
import sys,time,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from direct import *
SH=[[0,0,16,-32,16],[0,0,0,27/4*4,-27/4*4],[0,0,30,-120,150,-60],[0,1,-1]]   # time bumps vanishing at r=1; last one is a cone at the centre
KINK=True      # False: drop the shape with T'(0) != 0, so that the slice is smooth at the centre
def cut(seed):
    g=np.random.default_rng(seed); phi=np.zeros(5); T=np.zeros(6)
    phi[2]=g.uniform(-1.2,1.2); phi[3]=g.uniform(-.8,.8); phi[4]=g.uniform(-.5,.5)
    w=g.normal(size=4)*[1,.6,.8,.5]
    if not KINK: w[3]=0
    for c,b in zip(w,SH): T[:len(b)]+=c*np.array(b)
    o=g.normal(size=2)*g.choice([0,.3,1.]); return Cut(phi,T,o).scaled(g.uniform(.7,.97))
if __name__=='__main__':
    a,b,f=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    if len(sys.argv)>5 and sys.argv[5]=='smooth': KINK=False
    seeds=list(range(60)) if len(sys.argv)<5 or sys.argv[4]=='-' else [int(x) for x in sys.argv[4].split(',')]
    for s in seeds[a::b]:
        c=cut(s); t=time.time()
        try: q=Q5(c,p=4,n=7); R=Qraw(c,q[1],q[2],(1e-2,3e-3)); r='%d slope %.3f rawQ(.01) %.4f rawQ(.003) %.4f finite-part %.4f O %.4f mism %.1e %.0fs'%(s,c.slope(),R[0],R[1],q[0],q[3],np.max(np.abs(q[1]['C']-q[2]['C'])),time.time()-t)
        except Fail as e: r='%d slope %.3f FAIL %s %.0fs'%(s,c.slope(),e,time.time()-t)
        open(f,'a').write(r+'\n')
