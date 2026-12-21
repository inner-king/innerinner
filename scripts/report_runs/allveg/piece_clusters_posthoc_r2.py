# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Post-hoc [사후], not used by any verdict (teammate, 12-20): recorded pieces against physical clusters of the final particles.

Clusters: particles closer than 1.25 / 1.5 / 2 x the median nearest-neighbour distance are joined; a cluster counts above 1/30 of the particles
(a tenth of an ideal third, the recorded rule's limit). Every failed episode is printed, all episodes with -v.
"""
import glob, json, sys, numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
E="<LOGS>/onearm_dice_policy/allveg_r1/evals"
def comp(x,k):
    t=cKDTree(x); q=t.query_pairs(k,output_type="ndarray"); n=len(x)
    _,l=connected_components(coo_matrix((np.ones(len(q)),(q[:,0],q[:,1])),shape=(n,n)),directed=False)
    c=np.bincount(l); return l,c/n
for v,c in (("potato_gap2","398c036d"),("potato_gap2","fa144c34"),("garlic","fa144c34"),("garlic","398c036d"),("cucumber","398c036d"),("cucumber","fa144c34")):
    tab={}
    for p in sorted(glob.glob(f"{E}/{v}/*{c}*/chunk_*/ep_009??.npz")):
        if "track" in p: continue
        s=int(p[-7:-4]); x=np.load(p)["final_x_world"]; o=json.load(open(p[:-4]+".json"))["outcome"]
        t=cKDTree(x); nn=float(np.median(t.query(x,k=2)[0][:,1])); r=[]
        for f in (1.25,1.5,2.0):
            l,w=comp(x,f*nn); big=[i for i in np.argsort(-w) if w[i]>1/30]   # 'over a tenth of the ideal third', the recorded rule's size limit
            g=min([cKDTree(x[l==a]).query(x[l==b])[0].min() for k,a in enumerate(big) for b in big[k+1:]] or [np.nan])
            r.append((len(big),g*1e3))
        tab.setdefault((o["dice_basic"],o["dice"]["pieces_over_tenth"],r[1][0]),[]).append(s)
        if "-v" in sys.argv or not o["dice_basic"]: print(v,c[:4],s,"cuts",o["dice"]["cut_complete"],"rec",o["dice"]["pieces_over_tenth"],"| nn %.2f mm, clusters (1.25/1.5/2 nn): %s, min gap mm at 1.5: %.1f"%(nn*1e3,"/".join(str(a) for a,_ in r),r[1][1]),"edge above board",[round(q["measured_min_mm"],1) for q in o["cut_clearance"]])
    print("==",v,c,{f"basic={k[0]} recorded={k[1]} clusters={k[2]}":len(s) for k,s in sorted(tab.items())})
