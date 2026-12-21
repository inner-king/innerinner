import numpy as np,pandas as pd
d=pd.read_csv('rot_rows.csv');wrap=lambda a:(a+90)%180-90
L=('kitchen_mesh','kitchen_p1');rng=np.random.default_rng(1)
def lad(x,y):
    w=np.ones(len(x));
    for _ in range(60):
        A=np.c_[x,np.ones(len(x))];W=w[:,None];s=np.linalg.lstsq(A*np.sqrt(W),y*np.sqrt(w),rcond=None)[0];w=1/np.maximum(np.abs(y-A@s),1e-3)
    return s[0]
d['a']=wrap(d.ang-84);d['a0']=wrap(d.ang0-84);d['y']=d.yaw-84;d['tw']=wrap(d.ang-d.yaw)
f=d[d.cut==0]
print('출발 방향: ',f.groupby('kind').a0.describe().round(2).to_string());print('출발 방향과 두부 회전의 상관(정책)',np.corrcoef(f[f.kind=='policy'].a0,f[f.kind=='policy'].y)[0,1])
for pol in ['demo']+sorted(f[f.kind=='policy'].pol.unique()):
    for nm,m in(('학습',f.bg.isin(L)),('새',~f.bg.isin(L))):
        g=f[(f.pol==pol)&m]
        if len(g)<10: continue
        x,y=g.y.values,g.a.values;ls=np.polyfit(x,y,1)[0];B=[rng.integers(0,len(x),len(x)) for _ in range(2000)]
        l=[np.polyfit(x[i],y[i],1)[0] for i in B];la=[lad(x[i],y[i]) for i in B[:400]]
        # 출발 방향 · 두부 자리를 함께 넣은 식
        A=np.c_[x,g.a0,g.bx-g.bx.mean(),g.by-g.by.mean(),(g.bg==g.bg.iloc[0]).astype(float),np.ones(len(g))];full=np.linalg.lstsq(A,y,rcond=None)[0][0]
        ok=g[(g.tw.abs()<=5)].complete.astype(float);bad=g[(g.tw.abs()>5)].complete.astype(float)
        print('%-24s %s n%d LS %.0f (%.0f~%.0f) LAD %.0f (%.0f~%.0f) 함께넣은식 %.0f 큰어긋남>30도 %d |'%(pol[:24],nm,len(g),100*ls,*100*np.percentile(l,[2.5,97.5]),100*lad(x,y),*100*np.percentile(la,[2.5,97.5]),100*full,(g.tw.abs()>30).sum()),'어긋남 중앙 %.1f 표준편차 %.1f'%(g.tw.median(),g.tw.std()),'| 잘림 5도안 %d/%d 밖 %d/%d'%(ok.sum(),len(ok),bad.sum(),len(bad)))
for pol in('control_pos_act_mat_r1.json','tofu_seed0_9bcf90f_r1.json','tofu_dp_main_all4_d4e7d7e3_r1.json'):
    for b in('kitchen_mesh','kitchen_p1','mailbox','droid2_270'):
        g=f[(f.pol==pol)&(f.bg==b)]
        if len(g)>=8: print(pol[:12],b,len(g),'%.0f'%(100*np.polyfit(g.y,g.a,1)[0]))
