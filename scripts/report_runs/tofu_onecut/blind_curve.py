# [사후] 두부를 보지 않는 두 규칙(늘 같은 자리 / 출발 자리에서 그대로)의 합격 수를 합격선별로 기하 계산. 칼의 방향은 기준 방향 그대로(돌지 않음)
import json,glob,numpy as np
E='<TMP>/e2/evals_lidar/merged_p3n10_image_s0'
d=[json.load(open(p))['draw'] for p in sorted(glob.glob(E+'/ep_*.json'))]
pos={r['seed']:r for r in json.load(open('<LOGS>/final_veg/policy_design/position/episodes.json')) if r['setting']=='기준 s0'}
S=np.array([x['shift_m'] for x in d])*1e3;Y=np.radians([x['yaw_deg'] for x in d]);J=np.array([x['start_m'] for x in d])*1e3
print(list(next(iter(pos.values()))))
sy=np.array([pos[s]['s_y_mm'] for s in range(1000,1050)]);jy=np.array([pos[s]['j_y_mm'] for s in range(1000,1050)])
W=91.83567762374878
# 두부 틀의 축을 기준 yaw + yaw_deg로: s_y = -S·x sin + S·y cos 꼴에서 기준 yaw를 맞춤
best=min(((np.abs(-S[:,0]*np.sin(Y+a)+S[:,1]*np.cos(Y+a)-sg*sy).max(),a,sg) for a in np.radians(np.arange(-180,180,.1)) for sg in(1,-1)));print('축 맞춤 오차 mm, 기준 yaw(도)',best[0],np.degrees(best[1]))
a=best[1];n=np.array([-np.sin(a),np.cos(a)])          # 기준 방향에서 자른 줄의 법선
s=S@n;j=J[:,:2]@n
for nm,off in(('늘 같은 자리',-s),('출발 자리에서 그대로',j-s)):
    fr=0.5-np.abs(off/np.cos(Y))/W                    # 줄이 마주 보는 두 변을 지날 때의 작은 조각 몫
    for lab,f in(('방향 안 돌림',fr),('두부 틀 값(방향 맞춤)',0.5-np.abs((-sy if nm[0]=='늘' else jy-sy))/W)): print(nm,lab,[int((f>=t).sum()) for t in(.2,.25,.3,.35,.4,.45)])
