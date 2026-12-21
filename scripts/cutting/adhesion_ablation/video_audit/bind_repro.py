"""bind_rigid() 재현(12-06 밤 검토): 판마다 강체 조각 중 화면 메쉬 칸이 하나도 안 붙은(=화면에서 투명) 조각을 찾는다.

넘기기 직전 입자 자리·조각 번호(ep_*_phys/frames.npz 마지막 장)와 미리 자른 메쉬 칸의 입자 목록(mesh_cache/*/mesh.npz)으로
food_handoff.pieces_to_rigid + FoodMesh.bind_rigid 를 다시 계산한다. 한계: 솔버 piece_groups(덜 잘린 조각 묶기)를 재현 못 해
조각 번호 = 솔버 묶음으로 가정 — 208판 중 21판은 강체 이름이 기록과 다름(names_match=False). 출력 bind_repro.csv(약 2분 20초)."""
import json, sys, glob, csv
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'food'))  # scripts/cutting/food
from food_handoff import split_components

ROOT = Path(__file__).resolve().parents[4]  # 저장소 뿌리
EVAL = ROOT / 'Data/adh_main/eval'
OUT = ROOT / 'Data/adh_results/video_audit'
MIN_N = 200
mesh_by_rest = {}

def mesh_for(level_dir, x_rest):
    for mc in sorted((level_dir / 'mesh_cache').glob('*/mesh.npz')):
        key = str(mc)
        if key not in mesh_by_rest:
            src = np.load(mc.parent / 'src.npz')
            mesh_by_rest[key] = (src['x_rest'], np.load(mc))
        xr, A = mesh_by_rest[key]
        if xr.shape == x_rest.shape and np.allclose(xr, x_rest, atol=1e-6):
            info = json.loads((mc.parent / 'mesh.json').read_text())
            return [A[f'p{i}_idx'].astype(np.int64) for i in range(len(info['pieces']))]
    return None

rows = []
for jf in sorted(EVAL.glob('*_smolvla_s[12]/*/ep_*.json')):
    model = jf.parts[-3]; level = jf.parts[-2]
    if 'smoke' in model: continue
    arm = model.split('_')[0]; ts = int(model[-1]); seed = int(jf.stem[3:])
    j = json.loads(jf.read_text()); oc = j['outcome']; ho = oc.get('handoff') or {}; af = oc.get('after') or {}
    r = dict(arm=arm, ts=ts, level=level, seed=seed, handoff=bool(ho.get('done')), clean=oc.get('success_clean'))
    if not ho.get('done'):
        rows.append(r); continue
    final_names = [p['name'] for p in af.get('pieces_final', [])]
    pd = jf.parent / f'ep_{seed:05d}_phys'
    fr = np.load(pd / 'frames.npz')
    x, lab = fr['x'][-1].astype(float), fr['lab'][-1].astype(np.int64)
    spacing = float(json.loads(str(fr['meta']))['particle_size'])
    # groups = lab 그대로(모든 칼질 끝남 가정), 묶음마다 공간 덩어리로 나눔
    comp = np.full(len(x), -1, np.int64); names = []
    for gid in np.unique(lab):
        idx = np.flatnonzero(lab == gid)
        cl = split_components(x[idx], 1.5 * spacing) if len(idx) >= MIN_N else np.zeros(len(idx), np.int64)
        for k in range(int(cl.max()) + 1):
            sub = idx[cl == k]
            if len(sub) < MIN_N: continue
            comp[sub] = len(names); names.append(f'ep{seed}_piece_{gid}' if k == 0 else f'ep{seed}_piece_{gid}_{k}')
    r['names_match'] = names == final_names
    pieces_idx = mesh_for(jf.parent, fr['x_rest'])
    if pieces_idx is None:
        r['err'] = 'no mesh'; rows.append(r); continue
    bound = []
    for idx in pieces_idx:
        g = comp[idx]; u, c = np.unique(g, return_counts=True); bound.append(int(u[c.argmax()]))
    bound_names = [names[b] if b >= 0 else '-' for b in bound]
    unbound = [n for i, n in enumerate(names) if i not in set(bound)]
    glued = ho.get('glued', []); where = af.get('where', [])
    att = [g for g, w in zip(glued, where) if w == 'knife']
    r.update(bound=' '.join(n.split('_piece_')[1] if n != '-' else '-' for n in bound_names),
             unbound=' '.join(n.split('_piece_')[1] for n in unbound),
             glued=len(glued), att_end=af.get('attached_end'), att_names=' '.join(n.split('_piece_')[1] for n in att),
             att_invisible=sum(n in unbound for n in att), att_visible=sum(n not in unbound for n in att),
             glued_invisible=sum(n in unbound for n in glued), n_rigid=len(names), n_json=len(final_names))
    rows.append(r)

OUT.mkdir(parents=True, exist_ok=True)
out = OUT / 'bind_repro.csv'
keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0].keys()).index(k) if k in rows[0] else 99)
with out.open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['arm','ts','level','seed','handoff','clean','names_match','n_rigid','n_json','bound','unbound','glued','glued_invisible','att_end','att_names','att_invisible','att_visible','err'])
    w.writeheader(); [w.writerow(r) for r in rows]
print(len(rows), 'rows ->', out)
