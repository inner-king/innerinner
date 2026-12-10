"""[12-10] 감자·돼지 에피소드 거르기 (reports/92). 판 폴더(ep*/slice·julienne)의 meta.json 만 읽는다(numpy·그림 없음).
  python3 scripts/cutting/food_warp/qc_food.py <에피소드 폴더들(ep* 가 든 곳)> [--csv out.csv]
통과 기준(단계마다):
  ① 계획한 칼질 수만큼 칼질이 시작됨  ② 그 칼질이 모두 끝까지(cut_complete)  ③ 새 조각(200 입자 이상, 몸통 빼고) 수 ≥ 칼질 수
  ④ 칼질 면 이탈 최대 < 3.5 mm  ⑤ IK 오차 최대 < 5 mm  (계산 상자 벽 띠 경고는 기록만)
  채썰기는 ③ 대신 '모든 조각 수(크기 무관) ≥ 1 + 쌓은 편 수 × (칼질 수 + 1) − 1'(12-10 10:25 — 가장자리 채는 200 입자가 안 될 수 있음).
돌려주는 것: 판마다 단계별 통과 여부와 까닭(표·CSV). 학습 변환에는 통과한 단계 폴더만 넣는다(to_lerobot_food.py --exclude).
"""
import argparse
import csv
import json
import sys
from pathlib import Path


def check_stage(d):
    m = json.loads((d / "meta.json").read_text())
    w = m.get("warp") or {}
    st = d.name
    plan = int(m.get("passes", 0))
    reasons = []
    cuts = int(w.get("cuts", 0))
    comp = w.get("cut_complete") or []
    if st == "julienne":
        prev = int((json.loads((d.parent / "slice" / "meta.json").read_text()).get("warp") or {}).get("cuts", 0))
        new_comp = comp[prev:]
        n_stack = len((m.get("stack") or {}).get("order") or [])
        # [12-10 10:25] 쌓은 편마다 칼질 수만큼 갈렸는지는 모든 조각 수(크기 무관)로 본다: 몸통 1 + 편마다 (채 칼질 + 1).
        # 전에는 200 입자 넘는 조각만 셌는데, 편 가장자리 채(짧은 활꼴)는 200 이 안 돼 잘 썬 판도 떨어졌다(ep0015·0019, reports/92 7절).
        n_pieces = int(w.get("n_pieces") or len(w.get("pieces_200") or []))
        need = 1 + n_stack * (plan + 1) - 1
        if n_pieces < max(need, 1):
            reasons.append(f"조각 {n_pieces} < {need}")
    else:
        new_comp = comp
        n_pieces = len(w.get("pieces_200") or []) - 1
        if n_pieces < plan:
            reasons.append(f"편 {n_pieces} < {plan}")
    if len(new_comp) < plan:
        reasons.append(f"칼질 {len(new_comp)}/{plan}")
    if not all(bool(c) for c in new_comp):
        reasons.append(f"덜 잘림 {new_comp}")
    pdev = [float(v) for v in (w.get("plane_dev_mm") or [])]
    if pdev and max(pdev[-plan:] if plan else pdev) >= 3.5:
        reasons.append(f"면 이탈 {max(pdev):.1f} mm")
    if float(m.get("ik_err_max_mm", 0)) >= 5.0:
        reasons.append(f"IK {m['ik_err_max_mm']:.1f} mm")
    wall = any("wall band" in s for s in (w.get("warnings") or []))   # 경고만(넘어진 채 끝이 벽 띠에 닿음 — 화면으로 판단, 12-10)
    return dict(ep=d.parent.name, stage=st, task=m.get("task_key"), frames=m.get("frames"), plan=plan, cuts_new=len(new_comp),
                pieces=n_pieces, plane_dev_max=round(max(pdev), 2) if pdev else None, e_scale=m.get("e_scale"), wall_band=wall,
                ok=not reasons, why="; ".join(reasons))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("roots", nargs="+")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    for r in a.roots:
        for m in sorted(Path(r).rglob("meta.json")):
            if m.parent.name in ("slice", "julienne"):
                try:
                    rows.append(check_stage(m.parent))
                except Exception as e:  # noqa: BLE001
                    rows.append(dict(ep=m.parent.parent.name, stage=m.parent.name, ok=False, why=f"읽기 실패 {e!r}"))
    for x in rows:
        print(f"{x['ep']:8s} {x['stage']:9s} {'통과' if x['ok'] else '탈락'} {x.get('why', '')}")
    by = {}
    for x in rows:
        k = x.get("task") or x["stage"]
        by.setdefault(k, [0, 0])
        by[k][0] += int(bool(x["ok"]))
        by[k][1] += 1
    print("요약:", {k: f"{v[0]}/{v[1]}" for k, v in by.items()})
    if a.csv:
        keys = sorted({k for x in rows for k in x})
        with open(a.csv, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)
    return rows


if __name__ == "__main__":
    sys.exit(0 if main() is not None else 1)
