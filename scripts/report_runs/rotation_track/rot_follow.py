# [사후] 회전 추종률: 칼질마다 칼날의 방향(실제 손 자세)을 두부 회전에 회귀. 정책 · 배경 · 칼질 순서별. 시연은 양성 대조
import json,glob,os,sys,re,collections,numpy as np,pandas as pd
from scipy.spatial.transform import Rotation as Ro
P=json.load(open('dice_paths.json'));eps=[]
for k,p in P.items():
    f,bg,s=k.split('|')
    if p: eps.append(('food' if f.startswith('veg') else 'policy',f,bg,int(s),p))
import importlib;sys.path.insert(0,'recount_heel');import recount as R
eps+=[e for e in R.episodes() if e[0]=='demo']
BA='<LOGS>/one_arm_elrobot/dice_runner/evals/eval_ab2b39b_%s_v5b_visual_ab587427'
for bg in('kitchen_mesh','kitchen_p1','mailbox','droid2_270'):
    for q in sorted(glob.glob(BA%bg+'*/**/ep_*.json',recursive=True)): eps.append(('policy','first',bg,int(q[-10:-5]),q))
rows=[]
for kind,pol,bg,seed,p in eps:
    j=json.load(open(p));z=np.load(p[:-5]+'.npz',allow_pickle=True);S=z['steps'].astype(float);b=z['block'].astype(float)
    K=np.array(j['knife_in_eef']);rb=j['robot_files']['robot_base']['content'];B=np.eye(4);B[:3,:3]=Ro.from_euler('z',rb['yaw_rad']).as_matrix();B[:3,3]=rb['pos_m']
    st=z['state'].astype(float);T=np.tile(np.eye(4),(len(st),1,1));T[:,:3,:3]=Ro.from_quat(st[:,12:16]).as_matrix();T[:,:3,3]=st[:,9:12];T=B@T@K
    u=T[:,:3,0];ang=np.unwrap(np.arctan2(u[:,1],u[:,0]));ts=np.round((z['t'][:len(st)]-S[0,0])*120).astype(int)
    zr=1e3*(S[:,6]-(b[2]-b[6]/2));done=z['tick_cuts_done'].astype(int);n=len(S)
    tick=np.minimum(np.arange(len(st))*1,len(done)-1);h=np.interp(ts,np.arange(n),zr)
    comp=(j['outcome'].get('dice') or {}).get('cut_complete') or j['outcome'].get('cut_complete') or []
    for c in range(6):
        w=np.flatnonzero(done[tick]==c)
        if not len(w): continue
        lw=w[h[w]<8]
        if not len(lw): continue
        g=lw[:np.flatnonzero(np.diff(lw)>1)[0]+1] if (np.diff(lw)>1).any() else lw
        i=g[h[g]<=h[g].min()+2]
        org=1e3*T[i,:3,3].mean(0)
        rows.append(dict(kind=kind,pol=pol,bg=bg,seed=seed,cut=c,ang=np.degrees(np.median(ang[i])),ang0=np.degrees(ang[0]),yaw=np.degrees(b[3]),bx=1e3*b[0],by=1e3*b[1],ox=org[0],oy=org[1],complete=bool(comp[c]) if c<len(comp) else np.nan))
d=pd.DataFrame(rows);d.to_csv('rot_rows.csv',index=False);print(len(d))
