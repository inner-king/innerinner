import json,collections,numpy as np
from math import sqrt
P=json.load(open('dice_paths.json'))
g=collections.defaultdict(list)
for k,p in P.items():
    f,bg,s=k.split('|')
    if not p: continue
    j=json.load(open(p));o=j['outcome'];di=o.get('dice')or{}
    cl={c['cut']:c for c in o.get('cut_clearance') or []}
    g[(f[:28],bg)].append((int(s),di.get('cut_complete') or [],di.get('planned_cuts'),cl,di.get('pieces')))
TR=('kitchen_mesh','kitchen_p1')
pool=collections.defaultdict(lambda:[0,0]);oth=[0,0]
for grp,bgs in (('train',TR),('unseen',('mailbox','droid2_270'))):
  for pol in ('control_pos_act_mat_r1','tofu_seed0','tofu_seed1','tofu_smolvla','tofu_dp','veg'):
    inc=collections.Counter();n=collections.Counter();clr=collections.defaultdict(list);only1=0;N=0;exact=0;miss1=0
    for (f,bg),E in g.items():
        if not f.startswith(pol) or bg not in bgs: continue
        for s,cc,plan,cl,pc in E:
            N+=1
            if len(cc)==plan and cc and not cc[0] and all(cc[1:]): only1+=1
            for i,x in enumerate(cc[:plan]):
                n[i+1]+=1;inc[i+1]+=(not x)
                if i in cl: clr[i+1].append(cl[i]['measured_min_mm'])
    print(grp,pol,'N',N,'only-first-fails',only1,{i:f'{inc[i]}/{n[i]}' for i in sorted(n)},{i:round(float(np.median(clr[i])),2) for i in sorted(clr)})
j=json.load(open(next(p for k,p in P.items() if k.startswith('tofu_seed0'))))
print(json.dumps(j['outcome']['dice_plan'])[:900]);print(j['outcome']['cut_clearance'])
