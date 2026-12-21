# E4 rotation-follow: which of the 40 seed-2 runs enter the slope (n) and why the rest drop out. Same R.load/R.boot as fill_e4.py.
import sys,glob,os
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/recount_rot']
import numpy as np, pandas as pd, fill_tool as F, recount as R
root='<LOGS>/one_arm_elrobot/dice_runner/evals'; rows=[]
for bg in('kitchen_mesh','kitchen_p1'):
    d,=glob.glob(f'{root}/eval_*_{bg}_*21dab690')
    for s,v in sorted(F.load(d).items()):
        r=R.load(v[1],'seed2',bg,s); rows.append(r)
        print(bg,s,'포함' if not np.isnan(r['ang']) else '제외(첫 칼질 전에 칼날이 바닥 위 8 mm 안에 안 듦)','최저 %.1f mm'%r['depth_any'] if not np.isnan(r['depth_any']) else '', '발산' if v[2]['outcome']['sim_blown'] else '', '성공' if v[0] else '')
d=pd.DataFrame(rows); n,e,l,h=R.boot(d); print('회전 추종률 n=%d/%d %.1f (%.1f ~ %.1f)'%(n,len(d),e,l,h))
