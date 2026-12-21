# 깍둑썰기 첫 칼질의 회전 추종률: 독립 재계산. DEFINITION_ko.md 와 원자료(ep_*.json/.npz)만 씀.
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import json, glob, sys, collections
import numpy as np, pandas as pd
from scipy.spatial.transform import Rotation as Rot
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
LEARN = ('kitchen_mesh', 'kitchen_p1'); NEW = ('mailbox', 'droid2_270')
wrap = lambda a, h=90.0: (np.asarray(a, float) + h) % (2 * h) - h   # [-h, h)

def load(path, policy, bg, seed):
    j = json.load(open(path)); z = np.load(path[:-5] + '.npz', allow_pickle=True)
    b = z['block'].astype(float); yaw = np.degrees(b[3]); o = j['outcome']; dc = o['dice']
    base = j['robot_files']['robot_base']['content']; by = base['yaw_rad']
    K = np.array(j['knife_in_eef'], float); Rb = Rot.from_euler('z', by)
    Re = Rot.from_quat(z['state'][:, 12:16].astype(float))
    Rk = Rb.as_matrix() @ Re.as_matrix() @ K[:3, :3]
    raw = np.unwrap(np.arctan2(Rk[:, 1, 0], Rk[:, 0, 0])); ang = np.degrees(raw)
    pos = (Rb.as_matrix() @ (z['state'][:, 9:12].astype(float) + (Re.as_matrix() @ K[:3, 3])).T).T + np.array(base['pos_m'])
    t = z['t'].astype(float); cd = z['tick_cuts_done']; S = z['steps'].astype(float); ts = S[:, 0]
    h = (S[:, 6] - (b[2] - b[6] / 2)) * 1000
    after = np.flatnonzero(cd > 0); tend = t[after[0]] if len(after) else np.inf
    inwin = ts < tend
    r = dict(policy=policy, bg=bg, seed=seed, path=path, yaw=yaw, draw_yaw=j['draw']['yaw_deg'], sx=j['draw']['shift_m'][0] * 1000,
             sy=j['draw']['shift_m'][1] * 1000, tilt=j['draw']['tilt_deg'], held=o['held'], hand_drift=o['hand_drift_deg'],
             c0=bool(dc['cut_complete'][0]) if dc['cut_complete'] else False, n_cuts=o['n_cuts'],
             start_raw=float(wrap(ang[0])), start_state_t=t[0] - ts[0], cd0=int(cd[0]))
    r['start_unw'] = yaw + float(wrap(ang[0] - yaw))
    st = o.get('knife_strokes') or []
    r['axis0'] = st[0]['axis'] if st else None; r['stroke0_bottom'] = st[0]['bottom_mm'] if st else np.nan
    # steps 열 8,9(칼날 최저점 xy)가 칼의 x축 직선 위에 있는가: 수직 성분의 크기(mm). 사원수 순서와 부호의 확인
    q = np.interp(t, ts, S[:, 6]) < 0.035
    nn = np.c_[-Rk[:, 1, 0], Rk[:, 0, 0]]; nn /= np.linalg.norm(nn, axis=1)[:, None]
    dxy = np.c_[np.interp(t, ts, S[:, 8]), np.interp(t, ts, S[:, 9])] - pos[:, :2]
    r['axchk'] = float(np.median(np.abs((dxy * nn).sum(1)[q])) * 1000) if q.any() else np.nan
    r.update({f'q{i}': float(z['state'][0, i]) for i in range(7)})
    lo = (h < 8) & inwin
    def measure(a, e):
        m = h[a:e].min(); near = np.flatnonzero(h[a:e] <= m + 2) + a
        tt = ts[near]; v = np.interp(tt, t, ang)
        tick = (t >= tt.min() - 1e-6) & (t <= tt.max() + 1e-6)
        # 창이 여러 토막이어도 틱이 실제로 2 mm 안인 것만
        if tick.any(): tick &= np.interp(t, ts, h) <= m + 2
        vt = np.median(ang[tick]) if tick.any() else np.nan
        return m, np.median(v), vt, int(tick.sum()), v.max() - v.min()
    r['ang'] = r['ang_tick'] = r['depth'] = r['fold'] = np.nan; r['nt'] = 0; r['spread'] = np.nan; r['ang_entry'] = np.nan
    if lo.any():
        a = int(np.argmax(lo)); e = a + int(np.argmin(np.r_[lo[a:], False]))
        m, v, vt, nt, sp = measure(a, e)
        r.update(depth=m, fold=float(wrap(v)), ang=yaw + float(wrap(v - yaw)), ang_tick=(yaw + float(wrap(vt - yaw))), nt=nt, spread=sp, t_low=ts[a] - ts[0])
        up = np.flatnonzero(h[:a] > b[6] * 1000)            # 두부 윗면을 지나 들어간 순간
        if len(up): r['ang_entry'] = yaw + float(wrap(np.interp(ts[up[-1]], t, ang) - yaw))
    # 완화: 8 mm 조건 없이 첫 칼질 창의 최저점 (두부 윗면보다 내려간 경우만)
    r['ang_any'] = r['depth_any'] = np.nan
    below = (h < b[6] * 1000) & inwin
    if below.any():
        k = int(np.argmin(np.where(below, h, np.inf))); a = k; e = k
        while a > 0 and below[a - 1]: a -= 1
        while e < len(h) and below[e]: e += 1
        m, v, *_ = measure(a, e); r['ang_any'] = yaw + float(wrap(v - yaw)); r['depth_any'] = m
    # 두부 전체가 끝날 때까지 돈 각: 48x46x12 격자(마지막 축 z)와 2D Procrustes
    X = z['final_x_world'].astype(float); r['tofu_rot'] = r['tofu_mv'] = r['grid_rms'] = np.nan
    if len(X) == 48 * 46 * 12:
        gx, gy, _ = np.meshgrid((np.arange(48) + .5) / 48 - .5, (np.arange(46) + .5) / 46 - .5, np.arange(12), indexing='ij')
        G = np.c_[gx.ravel() * b[4], gy.ravel() * b[5]]; Y = X[:, :2] - X[:, :2].mean(0)
        w = np.vdot(G[:, 0] + 1j * G[:, 1], Y[:, 0] + 1j * Y[:, 1])
        r['tofu_rot'] = float(wrap(np.degrees(np.angle(w)) - yaw, 180)); r['tofu_mv'] = float(np.hypot(*(X[:, :2].mean(0) - b[:2])) * 1000)
    r['diff'] = r['ang'] - yaw
    return r

def slope(x, y): return np.polyfit(x, y, 1)[0] * 100
def boot(d, col='ang', x='yaw', B=2000, seed=0, f=slope):
    d = d.dropna(subset=[col]); n = len(d)
    if n < 4: return n, np.nan, np.nan, np.nan
    X, Y = d[x].values, d[col].values; rng = np.random.default_rng(seed)
    s = [f(X[i], Y[i]) for i in rng.integers(0, n, (B, n))]
    return (n, f(X, Y), *np.percentile(s, [2.5, 97.5]))
def line(tag, d, col='ang', **k):
    n, e, l, h = boot(d, col, **k); tot = len(d)
    dd = (d[col] - d['yaw']).dropna()
    print(f'{tag:58s} n={n:3d}/{tot:<3d} {e:7.1f} [{l:7.1f},{h:7.1f}]  차이 중앙 {dd.median():6.2f} sd {dd.std():5.2f} |차이|중앙 {dd.abs().median():5.2f}  방향sd {d[col].std():5.2f} yaw sd {d.loc[d[col].notna(),"yaw"].std():5.2f}')

def main():
    D = json.load(open(os.path.join(HERE, '..', 'dice_paths.json'))); R = []
    for k, p in D.items():
        if k.startswith('veg'): continue
        f, b, s = k.split('|'); R.append(load(p, f[:-5], b, int(s)))
    seen = {}; dup = 0
    for root in ('<DATA>/simfoundry_train_20261210/demos', '<LOGS>/one_arm_elrobot/dice_runner/demos'):
        for b in LEARN:
            for p in sorted(glob.glob(f'{root}/demo_9bcf90f_{b}_v5b_visual_mat_realwrist_r1/**/ep_*.json', recursive=True)):
                if not os.path.exists(p[:-5] + '.npz'): print('npz 없음', p); continue
                s = json.load(open(p))['seed']
                if (b, s) in seen: dup += 1; continue
                seen[b, s] = p; R.append(load(p, 'DEMO', b, s))
    d = pd.DataFrame(R); d['grp'] = np.where(d.bg.isin(LEARN), 'learn', 'new'); pd.set_option('display.width', 220, 'display.max_columns', 40)
    if os.environ.get('RECOUNT_PKL'): d.to_pickle(os.environ['RECOUNT_PKL'])
    print('시연 중복 뺌', dup, '시연 수', (d.policy == 'DEMO').sum())
    print('칼날 최저점이 칼의 x축 직선에서 벗어난 거리(mm) 중앙', d.axchk.median(), '최대', d.axchk.max())
    pol = ['DEMO'] + sorted(set(d.policy) - {'DEMO'})
    print('\n== 물음 1 (고친 값: 두부 yaw 기준으로 접음, 120 Hz 보간)')
    for p in pol:
        for g in ('learn', 'new'):
            q = d[(d.policy == p) & (d.grp == g)]
            if len(q): line(f'{p} {g}', q)
        for b in LEARN + NEW:
            q = d[(d.policy == p) & (d.bg == b)]
            if len(q): line(f'   {p} {b}', q)
    q = d[d.policy != 'DEMO']
    for g in ('learn', 'new'): line('모든 정책 ' + g, q[q.grp == g])
    print('\n== 글자 그대로 (절대 +-90 으로 접음)')
    for p in pol:
        for g in ('learn', 'new'):
            q = d[(d.policy == p) & (d.grp == g)]
            if len(q): print(f'{p} {g}', 'n=%d %.1f [%.1f, %.1f]' % boot(q, 'fold'), '접힌 판', int((q.ang - q.fold).abs().gt(1).sum()))
    print('\n== 배경 간 차이 (학습 - 새), %p')
    for p in pol[1:] + ['ALL']:
        q = d[(d.policy != 'DEMO') & ((d.policy == p) | (p == 'ALL'))].dropna(subset=['ang']); a, b = q[q.grp == 'learn'], q[q.grp == 'new']; rng = np.random.default_rng(1)
        s = [slope(*a.iloc[rng.integers(0, len(a), len(a))][['yaw', 'ang']].values.T) - slope(*b.iloc[rng.integers(0, len(b), len(b))][['yaw', 'ang']].values.T) for _ in range(2000)]
        print(f'{p:40s} {slope(a.yaw, a.ang)-slope(b.yaw, b.ang):6.1f} [{np.percentile(s,2.5):.1f}, {np.percentile(s,97.5):.1f}]')
    print('\n== 물음 2 출발')
    for p in pol:
        for g in ('learn', 'new'):
            q = d[(d.policy == p) & (d.grp == g)]
            if len(q): print(f'{p:40s} {g:5s} 시작 방향 평균 {q.start_unw.mean():.2f} sd {q.start_unw.std():.3f} 범위 {q.start_unw.min():.2f}..{q.start_unw.max():.2f} r(yaw) {q.start_unw.corr(q.yaw):.3f}', '기울기 n=%d %.2f [%.2f, %.2f]' % boot(q, 'start_unw'))
    print('\n== 물음 3: |차이|<=5 대 >5')
    e = d[d.policy != 'DEMO'].dropna(subset=['ang']).copy(); e['ad'] = e['diff'].abs(); e['in5'] = e.ad <= 5
    print('전체', e.groupby('in5').c0.agg(['sum', 'count', 'mean']).to_string())
    for p, q in e.groupby('policy'): print(p, {bool(k): f'{int(v.sum())}/{len(v)}' for k, v in q.groupby('in5').c0})
    for p, q in e.groupby(['grp', 'in5']): print(p, f'{int(q.c0.sum())}/{len(q)}')
    def strat(e, keys, B=20000):          # 층 안에서 섞는 순열 검정 + Mantel-Haenszel 비율 차
        num = den = 0; OR = [0, 0]
        for _, q in e.groupby(keys):
            a, b = q[q.in5].c0, q[~q.in5].c0; n = len(q)
            if len(a) and len(b):
                w = len(a) * len(b) / n; num += w * (a.mean() - b.mean()); den += w
                OR[0] += a.sum() * (len(b) - b.sum()) / n; OR[1] += b.sum() * (len(a) - a.sum()) / n
        obs = num / den; rng = np.random.default_rng(2); c = e.c0.values.astype(float); in5 = e.in5.values
        idx = list(e.groupby(keys).indices.values()); cnt = 0
        base = sum(c[i].sum() * in5[i].mean() for i in idx); T = (c * in5).sum() - base
        for _ in range(B):
            s = sum((rng.permutation(c[i]) * in5[i]).sum() for i in idx) - base; cnt += abs(s) >= abs(T) - 1e-9
        return f'비율 차 {100*obs:.1f} %p, OR_MH {OR[0]/OR[1] if OR[1] else np.inf:.2f}, 순열 p {(cnt+1)/(B+1):.4f}'
    e['all'] = 0; e['dq'] = pd.qcut(e.depth, 4, labels=False)
    for k in (['all'], ['policy'], ['policy', 'bg'], ['policy', 'grp'], ['policy', 'dq'], ['dq']): print(k, strat(e, k))
    for lab, q in (('깊이<=2 mm', e[e.depth <= 2]), ('깊이<=0 mm', e[e.depth <= 0])):
        print(lab, {bool(k): f'{int(v.sum())}/{len(v)}' for k, v in q.groupby('in5').c0}, strat(q, ['policy']))
    print('구간별', e.groupby(pd.cut(e.ad, [0, 2, 5, 8, 12, 90], include_lowest=True), observed=True).agg(c0=('c0', 'mean'), n=('c0', 'size'), depth=('depth', 'median')).to_string())
    print('깊이별', e.groupby(pd.cut(e.depth, [-9, -1, 0, 1, 2, 4, 8])).c0.agg(['mean', 'size']).to_string() if 0 else e.groupby(pd.cut(e.depth, [-9, -1, 0, 1, 2, 4, 8]), observed=True).c0.agg(['mean', 'size']).to_string())
    # 로지스틱 (뉴턴법): 절편=정책x배경군 + |차이| + 깊이
    for cols in (['ad'], ['ad', 'depth']):
        X = np.c_[pd.get_dummies(e.policy + e.grp).values.astype(float), e[cols].values]; y = e.c0.values.astype(float); w = np.zeros(X.shape[1])
        for _ in range(60):
            m = 1 / (1 + np.exp(-X @ w)); H = X.T * (m * (1 - m)) @ X + 1e-6 * np.eye(len(w)); w += np.linalg.solve(H, X.T @ (y - m) - 1e-6 * w)
        se = np.sqrt(np.diag(np.linalg.inv(H)))
        print('로지스틱', {c: f'OR/1단위 {np.exp(w[-len(cols)+i]):.3f} z {w[-len(cols)+i]/se[-len(cols)+i]:.2f}' for i, c in enumerate(cols)})
    print('시연', d[d.policy == 'DEMO'].c0.agg(['sum', 'count']).to_dict(), '|차이| 최대', d[d.policy == 'DEMO']['diff'].abs().max())
    print('\n== 물음 4 점검')
    print(d.groupby(['policy', 'bg']).agg(n=('yaw', 'size'), miss=('ang', lambda v: v.isna().sum()), miss_any=('ang_any', lambda v: v.isna().sum()), ax0=('axis0', lambda v: (v == 0).sum()), ax1=('axis0', lambda v: (v == 1).sum()), nt0=('nt', lambda v: (v == 0).sum()), spread=('spread', 'max'), big=('diff', lambda v: (v.abs() > 30).sum()), maxd=('diff', lambda v: v.abs().max()), tofu_rot_med=('tofu_rot', lambda v: v.abs().median()), tofu_rot_max=('tofu_rot', lambda v: v.abs().max()), tofu_mv=('tofu_mv', 'median'), drift=('hand_drift', 'max'), c0=('c0', 'mean')).round(2).to_string())
    print('빠진 판 yaw', d[d.ang.isna()][['policy', 'bg', 'seed', 'yaw', 'depth_any', 'ang_any', 'stroke0_bottom', 'axis0']].round(1).to_string())
    print('|차이|>30:', d[d['diff'].abs() > 30][['policy', 'bg', 'seed', 'yaw', 'ang', 'axis0']].round(1).to_string())
    def theil(x, y): return stats.theilslopes(y, x)[0] * 100
    def multi(q):
        q = q.dropna(subset=['ang']); X = np.c_[q[['yaw', 'sx', 'sy']], pd.get_dummies(q.bg).values].astype(float); return np.linalg.lstsq(X, q.ang.values, rcond=None)[0][0] * 100
    print('\n변형: 틱만 / 들어갈 때 / 깊이 조건 없음 / Theil-Sen / 위치+배경 통제 / 두부 안 돈 판(<3도) / 완전히 잘린 판 / 배경 다시 뽑기')
    for p in pol + ['ALL']:
        for g in ('learn', 'new'):
            q = d[((d.policy == p) | ((p == 'ALL') & (d.policy != 'DEMO'))) & (d.grp == g)]
            if not len(q): continue
            f = lambda q, c='ang': '%.0f[%.0f,%.0f]n%d' % ((lambda r: (r[1], r[2], r[3], r[0]))(boot(q, c)))
            qq = q.dropna(subset=['ang'])
            # 축 0 먼저: 칼날이 다른 축에 맞음 -> 45도로 접은 차이
            q2 = q.assign(a45=q.yaw + wrap(q['diff'], 45))
            print(f'{p[:30]:30s} {g:5s}', f(q, 'ang_tick'), f(q, 'ang_entry'), f(q, 'ang_any'), '%.0f' % theil(qq.yaw.values, qq.ang.values), '%.0f' % multi(q), f(q[q.tofu_rot.abs() < 3]), f(q[q.c0]), '접기45', f(q2, 'a45'), 'r=%.2f' % qq.yaw.corr(qq.ang))
    extra(d)

def extra(d):
    """물음 2-4 의 추가 점검."""
    e = d[d.policy != 'DEMO'].copy(); D = d[d.policy == 'DEMO']
    print('\n== 추가 점검')
    print('출발 방향이 83.985 에서 0.05도 넘게 벗어난 판', d[(d.start_unw - 83.985).abs() > .05].groupby('policy').size().to_dict())
    for n, q in (('시연', D), ('평가', e.drop_duplicates(['bg', 'seed']))):
        A = np.c_[q[[f'q{i}' for i in range(7)]].values, np.ones(len(q))]; y = q.yaw.values; w = np.linalg.lstsq(A, y, rcond=None)[0]
        r2 = 1 - ((y - A @ w) ** 2).sum() / ((y - y.mean()) ** 2).sum(); F = r2 / 7 / ((1 - r2) / (len(y) - 8)); print(n, '출발 관절 7개 -> yaw: n', len(y), 'R2 %.3f p %.2f' % (r2, stats.f.sf(F, 7, len(y) - 8)))
    rng = np.random.default_rng(3); K = {g: [x[['yaw', 'ang']].values for _, x in e[e.grp == g].dropna(subset=['ang']).groupby(['bg', 'seed'])] for g in ('learn', 'new')}
    B = {g: np.array([slope(*np.concatenate([k[i] for i in rng.integers(0, len(k), len(k))]).T) for _ in range(2000)]) for g, k in K.items()}
    for g in B: print('모든 정책, 시드 묶음 부트스트랩', g, np.percentile(B[g], [2.5, 97.5]).round(1))
    print('  학습-새', np.percentile(B['learn'] - B['new'], [2.5, 97.5]).round(1))
    for p, q in e.groupby(['policy', 'grp']):
        v = q.ang.notna()
        print(p, '|차이|<=30만 n=%d %.1f [%.1f, %.1f]' % boot(q[q['diff'].abs() <= 30]), '| 오차 rms %.2f, 늘 84도였다면 %.2f' % (np.sqrt((q['diff'] ** 2).mean()), np.sqrt(((83.98 - q.yaw[v]) ** 2).mean())))
    m = e[e.ang.isna()]; print('빠진 판 cut_complete[0]', int(m.c0.sum()), '/', len(m), m.groupby('grp').size().to_dict())
    a = e.dropna(subset=['ang_any']); print('얕은 판도 넣으면', a.groupby((a.ang_any - a.yaw).abs() <= 5).c0.agg(['sum', 'size']).to_dict())
    a = e.dropna(subset=['ang']).copy(); a['ad'] = a['diff'].abs(); a['in5'] = (a.ad <= 5).astype(float); a['ext'] = (a.yaw - 83.98).abs(); a['sd'] = a.bg + a.seed.astype(str); a['pb'] = a.policy + a.bg
    for t in (3, 4, 5, 6, 7, 8): print('문턱', t, [f'{int(a.c0[k].sum())}/{int(k.sum())}' for k in (a.ad <= t, a.ad > t)])
    def lpm(a, c, fe):
        X = np.c_[a[c].values.astype(float), *[pd.get_dummies(a[f]).values.astype(float) for f in fe]]; return np.linalg.lstsq(X, a.c0.values.astype(float), rcond=None)[0][0] * 100
    G = [x for _, x in a.groupby('sd')]; rng = np.random.default_rng(4)
    for c, fe in ((['in5'], ['pb']), (['in5', 'ext'], ['pb']), (['in5'], ['pb', 'sd']), (['in5', 'depth'], ['pb', 'sd'])):
        B = [lpm(pd.concat([G[i].assign(sd=n) for n, i in enumerate(rng.integers(0, len(G), len(G)))]), c, fe) for _ in range(1000)]
        print('선형확률모형(시드 묶음 부트스트랩)', c, '고정효과', fe, '%.1f %%p' % lpm(a, c, fe), np.percentile(B, [2.5, 97.5]).round(1))
    c = a[(a.depth - a.stroke0_bottom).abs() <= 1]
    print('잰 구간 = 기록된 첫 칼질(knife_strokes[0])인 판만', len(c), '/', len(a), c.groupby('in5').c0.agg(['sum', 'size']).to_dict(), '%.1f %%p (정책x배경)' % lpm(c, ['in5'], ['pb']))
    for p, q in c.groupby(['policy', 'grp']): print('   ', p, 'n=%d %.1f [%.1f, %.1f]' % boot(q))
    print('시연의 cut_complete[0], yaw별', D.groupby(pd.cut(D.yaw, [60, 94, 96.5, 100])).c0.agg(['sum', 'size']).to_dict(), 'yaw 범위', D.yaw.min(), D.yaw.max())
    # control_pos_act_mat_r1 은 다른 시연으로 학습: 학습 목록의 배경과 시연의 기울기
    f = '<LOGS>/onearm_dice_policy/train_mat_r1/ds_main/dice_base/meta/episode_sources.json'
    O = pd.DataFrame([load(v['npz'][:-4] + '.json', 'OLD', v['background'], v['seed']) for v in json.load(open(f)).values() if os.path.exists(v['npz'][:-4] + '.json')])
    print('control_pos 학습 시연', O.groupby('bg').size().to_dict(), 'n=%d %.1f [%.1f, %.1f]' % boot(O))

if __name__ == '__main__': main()
