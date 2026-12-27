import sys,json,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from direct import *; import time
f,p,n,sig,h=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5])
if f=='sin': c=Cut(o=(0,1)).scaled(.95)
elif f=='flat': c=Cut()
else: b=json.load(open(f)); c=Cut(b['phi'],b['T'],b['o'])
t=time.time(); q=Q5(c,p=p,n=n,sig=sig,hmax=h); print(f,'p%d n%d sig%.2f hmax%.2f'%(p,n,sig,h),'raw Q(.01,.003,.001)',Qraw(c,q[1],q[2]),'finite-part %.4f mism %.1e slope %.3f %.0fs'%(q[0],np.max(np.abs(q[1]['C']-q[2]['C'])),c.slope(),time.time()-t),flush=True)
