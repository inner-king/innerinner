import json,glob,os,collections,sys
R='<LOGS>/onearm_dice_policy/bg_diversity_team/out_recount/'
fs=[f for f in sorted(os.listdir(R)) if f.endswith('.json') and (f.startswith('tofu_') and 'main_B' not in f and 'train' not in f or f.startswith('veg_') or f=='control_pos_act_mat_r1.json')]
out={};paths={}
import functools
@functools.lru_cache(None)
def idx(run):
    m={}
    for root in [run]+[x+run.replace('<LOGS>','') for x in ()]:
        for q in glob.glob(root+'/**/ep_*.json',recursive=True): m[int(os.path.basename(q)[3:-5])]=q
    return m
def find(b,d,bg,e):
    for r in d['runs']:
        if r['background']!=bg: continue
        run=r['run']
        for root in [run]+['<LOGS_OVERFLOW>/remote_collect_20261211/'+s+run for s in ('<server>','<server>','<server>','<server>','<server>')]+['<LOGS_OVERFLOW>/remote_collect_20261211/'+s+'/'+run.split('<LOGS>/')[-1] for s in ('<server>','<server>','<server>','<server>','<server>')]:
            q=idx(root).get(e['seed'])
            if q: return q
for f in fs:
    d=json.load(open(R+f))
    for bg,b in d['backgrounds'].items():
        n=0;miss=0;comp=collections.Counter();cuts=collections.Counter();firstfail=collections.Counter();per=[];kinds=collections.Counter();exact=0
        for e in b['episodes']:
            p=e.get('ep_json')
            if not p or not os.path.exists(p): p=find(b,d,bg,e)
            if not p or not os.path.exists(p): miss+=1;continue
            j=json.load(open(p));di=j['outcome'].get('dice') or {}
            cc=di.get('cut_complete');plan=di.get('planned_cuts');n+=1
            cuts[di.get('n_cuts')]+=1
            k=sum(bool(x) for x in (cc or []));comp[k]+=1
            paths[f+'|'+bg+'|'+str(e['seed'])]=p;per.append((e['seed'],e['success'],di.get('n_cuts'),cc,di.get('pieces')))
            if not e['success']:
                ff=next((i+1 for i,x in enumerate(cc or []) if not x),None);firstfail[ff]+=1
        print(f[:44],bg,'n',n,'miss',miss,'succ',b['success'],'cuts',dict(sorted(cuts.items(),key=str)),'complete',dict(sorted(comp.items())),'firstfail',dict(sorted(firstfail.items(),key=str)))
        out[f+'|'+bg]=per
json.dump(out,open('<TMP>/dice_cuts.json','w'))

json.dump(paths,open('<TMP>/dice_paths.json','w'))
