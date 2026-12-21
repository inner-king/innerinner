import numpy as np,pandas as pd
d=pd.read_csv('rot_rows.csv');d['ang']=(d.ang+180)%360-180;d['ang0']=(d.ang0+180)%360-180
rng=np.random.default_rng(0)
def wrap(a): return (a+90)%180-90
def fit(g):
    y0=g.yaw.median();x=g.yaw.values-y0;y=wrap(g.ang.values-np.median(g.ang));s,c=np.polyfit(x,y,1)
    bs=[np.polyfit(x[i],y[i],1)[0] for i in (rng.integers(0,len(x),len(x)) for _ in range(2000))]
    return len(x),s,*np.percentile(bs,[2.5,97.5]),np.median(y-x),np.std(y-x)
L=('kitchen_mesh','kitchen_p1')
for kind,pol in [('demo','demo')]+[('policy',p) for p in sorted(d[d.kind=='policy'].pol.unique())]+[('food',p) for p in sorted(d[d.kind=='food'].pol.unique())]:
    for bgn,m in(('학습',d.bg.isin(L)),('새',~d.bg.isin(L))):
        g=d[(d.kind==kind)&(d.pol==pol)&m]
        if not len(g): continue
        out=[]
        for c in range(6 if kind!='food' else 2):
            q=g[g.cut==c]
            if len(q)>=12: n,s,a,b,_,sd=fit(q);out.append('%d번 %3.0f%%(%.0f~%.0f) n%d'%(c+1,100*s,100*a,100*b,n))
        print(pol[:28],bgn,'|',' · '.join(out))
g=d[(d.kind=='demo')&(d.cut==0)];print('출발 칼 방향 - 두부 (기준 회전일 때)',(wrap(g.ang0-g.yaw)).describe().round(1).to_dict());print('첫 칼질 칼 방향 - 두부',wrap(g.ang-g.yaw).describe().round(2).to_dict());print('출발 방향 자체',g.ang0.describe().round(2).to_dict(),'두부 회전',g.yaw.describe().round(1).to_dict())
