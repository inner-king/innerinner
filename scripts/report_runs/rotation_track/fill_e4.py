# E4 result box: counts k/40 by the locked rule, references vs seeds 0 and 1, plus the appended rotation-follow value (PLAN_rot_E2_E4_r1_ko.md).
# usage: fill_e4.py <8 hex of the seed-2 checkpoint md5> [root of evals]    test: fill_e4.py ef881560 <DATA>/simfoundry_train_20261210/evals_collect/tofu_seed1_9bcf90f
import sys,glob,os,collections
H=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[H,H+'/recount_rot']
import numpy as np, fill_tool as F, recount as R
m=sys.argv[1]; root=sys.argv[2] if len(sys.argv)>2 else '<LOGS>/one_arm_elrobot/dice_runner/evals'
A={}; rows=[]
for bg,s0 in(('kitchen_mesh',900),('kitchen_p1',1900)):
    ds=glob.glob(f'{root}/eval_*_{bg}_*{m}'); assert len(ds)==1,(bg,ds)
    r=F.load(ds[0]); want=range(s0,s0+20); miss=[s for s in want if s not in r]; extra=[s for s in r if s not in want]
    assert not extra,extra
    print(bg,'기록',len(r),'없는 판(실패로 셈)',miss,'성공',sum(v[0] for v in r.values()),'/20 시드',[s for s in r if r[s][0]])
    for s in want: A[s]=r.get(s,(False,None,None))
    rows+=[R.load(v[1],'seed2',bg,s) for s,v in r.items() if os.path.exists(v[1][:-5]+'.npz')]
k=sum(v[0] for v in A.values()); print(f'합계 {k}/40 Wilson',*['%.0f'%(100*x) for x in F.wilson(k,40)])
for h in('tofu_seed0_9bcf90f','tofu_seed1_9bcf90f'): print('짝 비교(참고)',h,F.pair(A,F.policy(h)))
c=collections.Counter();
for s,v in A.items():
    if v[2]:
        o=v[2]['outcome']; cc=o['dice']['cut_complete']; c['첫 칼질 완료']+=bool(cc and cc[0]); c['칼질 수=6']+=o['n_cuts']==6; c['첫 칼질 시작']+=bool(cc); c['그 밖 완료']+=sum(map(bool,cc[1:])); c['그 밖 시작']+=len(cc)-1 if cc else 0
print(dict(c)); import pandas as pd
d=pd.DataFrame(rows); n,e,l,h=R.boot(d); print('회전 추종률 n=%d/%d %.0f (%.0f ~ %.0f)'%(n,len(d),e,l,h))
