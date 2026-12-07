"""영상 점검(docs/FOOD_CUTTING_PROGRESS_ko.md 9절) 숫자 다시 세기. 먼저 bind_repro.py 를 돌려 bind_repro.csv 를 만든다."""
import json, sys, csv
from math import comb
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'div_eval'))
from div_common import EVAL, AFFECTED, DIV_SEEDS, MAIN_SEEDS, free_slices, judge_free, TOL

BIND = {(r['arm'], int(r['ts']), r['level'], int(r['seed'])): r for r in csv.DictReader(open(Path(__file__).resolve().parents[4] / 'Data/adh_results/video_audit/bind_repro.csv'))}
# 재현이 이름에서 어긋난 두 판은 화면으로 확인함(칼 깨끗하게 보임 = 투명)
FORCE_INVIS = {('A1', 1, 'L084', 1007), ('A1', 1, 'L084', 1015)}
OOD = {('L084wide', 1004), ('L084wide', 1009)}

def load(arm, ts, lv, s):
    f = EVAL / f'{arm}_smolvla_s{ts}' / lv / f'ep_{s:05d}.json'
    oc = json.loads(f.read_text())['outcome']; c = oc.get('cut') or {}; af = oc.get('after') or {}; ho = oc.get('handoff') or {}
    ok, sl4 = judge_free(oc)
    allsl = free_slices(c.get('pieces_free') or [])
    contiguous = all(a['x_mm'] - b['x_mm'] <= 0.5 * (a['thickness_mm'] + b['thickness_mm']) + 1.5 for a, b in zip(allsl, allsl[1:]))
    sl4_noto = (len(allsl) == 4 and all(abs(p['thickness_mm'] - 3) <= TOL for p in allsl) and contiguous
                and bool(oc.get('held')) and not c.get('sim_blown') and c.get('reason') != 'timeout_in_food')
    cuts = int(c.get('cuts_begun') or 0)
    t0 = [q['t0_s'] for q in (c.get('per_cut') or [])]
    b = BIND.get((arm, ts, lv, s), {})
    invis_only = False
    if oc.get('success_clean') is False and ho.get('done'):
        invis_only = (arm, ts, lv, s) in FORCE_INVIS or (b.get('att_invisible') not in (None, '', '0.0', '0') and b.get('att_visible') in ('0.0', '0'))
    return dict(cut_free=ok, sl4_noto=sl4_noto, strict4=sl4_noto and cuts == 4, cut_rule=bool(oc.get('success_cut')),
                clean=bool(oc.get('success_clean')), vclean=bool(oc.get('success_clean')) or invis_only, invis_only=invis_only,
                cuts=cuts, n_sl=len(allsl), th=[round(p['thickness_mm'], 2) for p in allsl], reason=c.get('reason'),
                gaps=[round(y - x, 2) for x, y in zip(t0, t0[1:])], taps=af.get('taps'), drift=oc.get('hand_drift_mm_max'),
                glued=af.get('glued'), att=af.get('attached_end'), hreason=ho.get('reason'), done=bool(ho.get('done')),
                glued_invis=b.get('glued_invisible'))

scenes = [('L084', ts, s) for ts in (1, 2) for s in MAIN_SEEDS] + [(lv, ts, s) for lv in ('L084dia', 'L084cam', 'L084wide') for ts in (1, 2) for s in DIV_SEEDS]
E = {(lv, ts, s): {a: load(a, ts, lv, s) for a in ('A0', 'A1c', 'A1')} for lv, ts, s in scenes}
def is_norm(k): return not (k[0] == 'L084' and k[2] in AFFECTED)
groups = {'L084 정상(32)': [k for k in E if k[0] == 'L084' and is_norm(k)], '새 조건(30)': [k for k in E if k[0] != 'L084'],
          '전체 정상(62)': [k for k in E if is_norm(k)], 'OOD 제외(58)': [k for k in E if is_norm(k) and (k[0], k[2]) not in OOD],
          '70 전부': list(E)}
for lv in ('L084dia', 'L084cam', 'L084wide'): groups[lv] = [k for k in E if k[0] == lv]

def mcn(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)

for crit in ('cut_free', 'sl4_noto', 'strict4', 'clean', 'vclean'):
    print(f'== {crit}')
    for g, ks in groups.items():
        cnt = {a: sum(E[k][a][crit] for k in ks) for a in ('A0', 'A1c', 'A1')}
        line = f'  {g:14s} n={len(ks):2d} ' + ' '.join(f'{a} {cnt[a]:2d}({100*cnt[a]/len(ks):5.1f}%)' for a in cnt)
        for x, y in (('A1c', 'A0'), ('A1', 'A0'), ('A1', 'A1c')):
            b = sum(E[k][x][crit] and not E[k][y][crit] for k in ks); c = sum(E[k][y][crit] and not E[k][x][crit] for k in ks)
            line += f' | {x}-{y} {b}/{c} p={mcn(b, c):.4f}'
        print(line)
# 학습 seed 별 strict4 (정상 62 → 31씩)
for ts in (1, 2):
    ks = [k for k in groups['전체 정상(62)'] if k[1] == ts]
    print('strict4 ts', ts, len(ks), {a: sum(E[k][a]['strict4'] for k in ks) for a in ('A0', 'A1c', 'A1')})
print('L084cam A0 cut_free/strict4', sum(E[k]['A0']['cut_free'] for k in groups['L084cam']), sum(E[k]['A0']['strict4'] for k in groups['L084cam']))
# 기존 cut_free 통과인데 strict4 실패
for a in ('A0', 'A1c', 'A1'):
    xs = [(k, E[k][a]) for k in groups['전체 정상(62)'] if E[k][a]['cut_free'] and not E[k][a]['strict4']]
    print('cut_free O but strict4 X', a, len(xs), [(k, r['cuts'], r['n_sl'], r['reason']) for k, r in xs])
print('cuts>4 all 210:', {a: sum(E[k][a]['cuts'] > 4 for k in E) for a in ('A0', 'A1c', 'A1')})
# 멈춤(칼질 시작 사이 > 4 s), OOD 제외 58
for a in ('A0', 'A1c', 'A1'):
    st = []
    for k in groups['OOD 제외(58)']:
        r = E[k][a]; big = [(i + 1, g) for i, g in enumerate(r['gaps']) if g > 4]
        if big or r['reason'] == 'timeout_in_food' or (r['reason'] or '').startswith('timeout'):
            st.append((k, r['cuts'], big, r['reason']))
    print('stall', a, len(st)); [print('   ', x) for x in st]
# 손 안 칼 밀림
for a in ('A0', 'A1c', 'A1'):
    d = [(E[k][a]['drift'] or 0, E[k][a]['taps'] or 0) for k in E]
    big = [x for x in d if x[0] > 3]
    print('drift', a, 'max', max(x[0] for x in d), '>3mm', len(big), 'taps0', sum(t == 0 for _, t in d), 'taps0&>3', sum(x[0] > 3 and x[1] == 0 for x in d),
          'taps>=1', sum(t >= 1 for _, t in d), 'taps>=1&>3', sum(x[0] > 3 and x[1] >= 1 for x in d),
          'median(taps>=1)', round(float(np.median([x[0] for x in d if x[1] >= 1])), 2) if any(x[1] >= 1 for x in d) else None)
# A1 떼기 실패 분해
f = [(k, E[k]['A1']) for k in E if not E[k]['A1']['clean']]
print('A1 clean fail', len(f), 'invis_only', sum(r['invis_only'] for _, r in f))
print('A1 visible fails:'); [print('   ', k, r['hreason'], f"{r['glued']}->{r['att']}", 'taps', r['taps'], 'drift', r['drift'], 'cuts', r['cuts']) for k, r in f if not r['invis_only']]
cr = [E[k]['A1'] for k in E]
for v in (True, False):
    xs = [r for r in cr if r['cut_rule'] == v]
    print('A1 cut_rule', v, len(xs), 'clean', sum(r['clean'] for r in xs), 'invis fail', sum(r['invis_only'] for r in xs), 'vis fail', sum((not r['clean']) and not r['invis_only'] for r in xs))
print('A1 clean & glued_invisible>0:', sum(r['clean'] and r['glued_invis'] not in (None, '', '0', '0.0') for r in cr))
print('A0 clean True:', [k for k in E if E[k]['A0']['clean']], ' A0 taps>0:', [(k, E[k]['A0']['taps']) for k in E if (E[k]['A0']['taps'] or 0) > 0],
      ' A1c taps>0:', [(k, E[k]['A1c']['taps']) for k in E if (E[k]['A1c']['taps'] or 0) > 0])
# L084q
for s in AFFECTED:
    r = load('A0', 1, 'L084q', s)
    print('L084q A0 s1', s, 'cut_free', r['cut_free'], 'strict4', r['strict4'], 'cuts', r['cuts'], 'n_sl', r['n_sl'], r['th'], r['reason'])
# L084 기본에서 A0 cut_free 실패 판
print('A0 L084 normal cut_free X:', [(k, E[k]['A0']['gaps'], E[k]['A0']['th']) for k in groups['L084 정상(32)'] if not E[k]['A0']['cut_free']])
print('A0 L084 s2 1015:', E[('L084', 2, 1015)]['A0']['gaps'], E[('L084', 2, 1015)]['A0']['th'])
json.dump({f'{k[0]}|{k[1]}|{k[2]}': v for k, v in E.items()}, open(Path(__file__).resolve().parents[4] / 'Data/adh_results/video_audit/verify_E.json', 'w'), ensure_ascii=False, default=str)

# ---- 12-06 밤 추가: 넘긴 뒤 손 끝 이동(state 9~11 = 손 끝 자리 m), 칼이 이미 깨끗한 뒤 도마 친 횟수, 넘김 방식별 실패
print('\n== 넘긴 뒤 손 끝 이동(mm): 판 수, 넘긴 자리에서 가장 먼 거리 가운데값, 움직인 길이 가운데값')
for a in ('A0', 'A1c', 'A1'):
    far, path = [], []
    for (lv, ts, s) in E:
        z = np.load(EVAL / f'{a}_smolvla_s{ts}' / lv / f'ep_{s:05d}.npz'); h = int(z['handoff_tick'])
        if h <= 0: continue
        p = z['state'][h:, 9:12]
        far.append(1e3 * np.linalg.norm(p - p[0], axis=1).max()); path.append(1e3 * np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    print(f'  {a}: {len(far)} 판, 먼 거리 {np.median(far):.1f}, 길이 {np.median(path):.1f}')

def tap_steps(ez, bt, hi=0.012, lo=0.002):   # food_policy_eval.count_taps 와 같은 규칙, 친 물리 단계 번호
    out, armed = [], False
    for i, z_ in enumerate(ez):
        if z_ > bt + hi: armed = True
        elif armed and z_ < bt + lo: out.append(i); armed = False
    return out
n_ep, n_tap, tot = 0, 0, 0
for (lv, ts, s) in E:
    d = EVAL / f'A1_smolvla_s{ts}' / lv; z = np.load(d / f'ep_{s:05d}.npz'); h = int(z['handoff_tick'])
    af = json.loads((d / f'ep_{s:05d}.json').read_text())['outcome']['after']
    ez = np.asarray(z['edge_z'], float); spt = len(ez) // len(z['t']); ea = ez[h * spt:]
    bt = next((b for b in np.arange(ea.min() - 0.004, ea.min() + 0.004, 0.0005) if len(tap_steps(ea, b)) == af.get('taps')), ea.min() + 0.001)
    att = np.asarray(af['attached_hist']); t0 = int(np.argmax(att == 0)) if (att == 0).any() else None
    e_ = sum(i // spt >= t0 for i in tap_steps(ea, bt)) if t0 is not None else 0
    tot += af.get('taps') or 0
    if e_: n_ep += 1; n_tap += e_
print(f'\n== A1: 칼에 물리로도 아무것도 안 남은 뒤 도마를 친 판 {n_ep}판·{n_tap}번 (전체 친 횟수 {tot}) — 도마 면 높이는 기록 taps 와 같게 맞춘 근사')
import collections
for nm, cond in (('전체', lambda r: True), ('칼 깨끗 X', lambda r: not r['clean']), ('보이는 편 남음', lambda r: not r['clean'] and not r['invis_only'])):
    print('A1 넘김 방식', nm, dict(collections.Counter(E[k]['A1']['hreason'] for k in E if cond(E[k]['A1']))))
