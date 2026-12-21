"""[12-09] 두부 합성 에피소드 품질 거르기 → 학습에 쓸 판만 남긴 폴더(심볼릭 링크) + 판별 점검표.

빼는 판(12-09 점검에서 찾은 문제, reports/89_tofu_gs/README 4-6):
  ① 관절 오감: 계획 관절(행동 라벨)이 10 fps 프레임마다 3° 넘게 +,−,+ 로 번갈아 뜀(팔이 안 닿는 공중 자세에서 IK 가 두 풀이를 오감)
  ② 관절 튐: 10 fps 프레임 사이 관절 변화가 jump_max°(기본 15°, 실제 녹화 2부 최대 15.4°·99 % 1.0°) 넘음
  ③ 칼질 중 IK 오차: 밀기·톱질·흔들기 동안 칼 자리 오차가 ik_max mm(기본 3) 넘음 → 편 두께가 계획과 다름
사용: ${PYTHON:-python3} scripts/cutting/tofu_gs/qc_episodes.py <에피소드 폴더> <남길 판 링크 폴더> [--jump_max 15] [--ik_max 3] [--per_kind 80]
  예: … data/tofu_gs/episodes_v2 data/tofu_gs/episodes_v2_keep  →  to_lerobot.py --src data/tofu_gs/episodes_v2_keep
점검표는 <에피소드 폴더>/qc.csv, 요약은 표준 출력.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

CUT = ("push", "saw", "rock")


def check(ep, jump_max, ik_max):
    st = [json.loads(l) for l in open(ep / "states.jsonl")]
    m = json.load(open(ep / "meta.json"))
    key = "q_cmd_deg" if "q_cmd_deg" in st[0] else "q_deg"
    q = np.array([s[key][:7] for s in st])
    qe = np.array([s["q_deg"][:7] for s in st])
    dd = np.diff(q, axis=0)
    osc = (np.abs(dd[1:]) > 3) & (np.abs(dd[:-1]) > 3) & (np.sign(dd[1:]) != np.sign(dd[:-1]))
    ff = int(osc.any(1).sum())
    jump = float(max(np.abs(dd).max(), np.abs(np.diff(qe, axis=0)).max()))
    e_cut = [s["ik_err_mm"] for s in st if s["phase"].rstrip("0123456789") in CUT]
    ik_cut = float(max(e_cut)) if e_cut else 0.0
    why = []
    if ff:
        why.append(f"관절 오감 {ff}프레임")
    if jump > jump_max:
        why.append(f"관절 튐 {jump:.1f}°")
    if ik_cut > ik_max:
        why.append(f"칼질 중 IK 오차 {ik_cut:.1f} mm")
    return {"ep": ep.name, "seed": m.get("seed"), "kind": m.get("kind"), "frames": len(st), "dart": m.get("dart"),
            "flipflop_frames": ff, "jump_max_deg": round(jump, 2), "ik_cut_max_mm": round(ik_cut, 2),
            "keep": not why, "why": "; ".join(why)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("keep_dir")
    ap.add_argument("--jump_max", type=float, default=15.0)
    ap.add_argument("--ik_max", type=float, default=3.0)
    ap.add_argument("--per_kind", type=int, default=0, help="종류(얇게/두껍게)마다 seed 순서로 통과 판을 이만큼만 남김(0 = 전부)")
    a = ap.parse_args()
    src, kd = Path(a.src).resolve(), Path(a.keep_dir)
    rows = [check(ep, a.jump_max, a.ik_max) for ep in sorted(src.glob("ep*")) if (ep / "meta.json").exists()]
    kd.mkdir(parents=True, exist_ok=True)
    for old in kd.glob("ep*"):
        if old.is_symlink():
            old.unlink()
    kept = {}
    for r in sorted(rows, key=lambda r_: r_["seed"]):
        if r["keep"]:
            k = str(r["kind"])
            if a.per_kind and kept.get(k, 0) >= a.per_kind:
                r["keep"], r["why"] = False, f"종류별 {a.per_kind}판 넘음(통과)"
                continue
            kept[k] = kept.get(k, 0) + 1
            os.symlink(src / r["ep"], kd / r["ep"])
    with open(src / "qc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for kind in sorted({str(r["kind"]) for r in rows}):              # v1 meta 에는 kind 가 없음(None = v1 두껍게)
        R = [r for r in rows if str(r["kind"]) == kind]
        print(f"{kind}: {len(R)}판 중 남김 {sum(r['keep'] for r in R)}")
    for r in rows:
        if not r["keep"]:
            print("  뺌", r["ep"], r["kind"], "DART" if r["dart"] else "", r["why"])
    print(f"점검표 {src / 'qc.csv'}, 남긴 판 링크 {kd}/")


if __name__ == "__main__":
    main()
