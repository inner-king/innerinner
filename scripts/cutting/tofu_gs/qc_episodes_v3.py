"""[12-09] v3 두부 합성 에피소드 품질 거르기 → 남길 판 링크 폴더 + qc.csv.

v2 기준(① 관절 오감 0 ② 관절 튐 <= 15° ③ 칼질 중 IK 오차 <= 3 mm)에 v3 기준 추가:
  ③ 확장: push·saw·rock 뿐 아니라 up(빼 올리기) 중 IK 오차도 <= ik_max(기본 3 mm)
  ④ up 절단면 이탈(up_blade_plane_drift_mm) <= up_lat_max(기본 5 mm)
  ⑤ 다가가기 내려오기 칼 최대 속도 <= 12 cm/s, 다가가기 관절 최대 속도 <= 45 °/s
사용: ${PYTHON:-python3} scripts/cutting/tofu_gs/qc_episodes_v3.py <에피소드 폴더> <남길 판 링크 폴더> [--per_kind 80]
"""
import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np

CUT_V3 = ("push", "saw", "rock", "up")


def check(ep, jump_max=15.0, ik_max=3.0, up_lat_max=5.0, ap_v_max=12.0, ap_w_max=45.0):
    st = [json.loads(l) for l in open(ep / "states.jsonl")]
    m = json.load(open(ep / "meta.json"))
    key = "q_cmd_deg" if "q_cmd_deg" in st[0] else "q_deg"
    q = np.array([s[key][:7] for s in st])
    qe = np.array([s["q_deg"][:7] for s in st])
    dd = np.diff(q, axis=0)
    osc = (np.abs(dd[1:]) > 3) & (np.abs(dd[:-1]) > 3) & (np.sign(dd[1:]) != np.sign(dd[:-1]))
    ff = int(osc.any(1).sum())
    jump = float(max(np.abs(dd).max(), np.abs(np.diff(qe, axis=0)).max()))
    e_cut = [s["ik_err_mm"] for s in st if s["phase"].rstrip("0123456789") in CUT_V3]
    ik_cut = float(max(e_cut)) if e_cut else 0.0
    up_lat = abs(float(m.get("up_blade_plane_drift_mm", 0.0)))
    ap = m.get("approach") or {}
    ap_v = float(ap.get("descend_vmax_cm_s") or 0.0)
    ap_w = float(ap.get("ap_wmax_deg_s") or 0.0)
    why = []
    if ff:
        why.append(f"관절 오감 {ff}프레임")
    if jump > jump_max:
        why.append(f"관절 튐 {jump:.1f}°")
    if ik_cut > ik_max:
        why.append(f"칼질·up IK 오차 {ik_cut:.1f} mm")
    if up_lat > up_lat_max:
        why.append(f"up 절단면 이탈 {up_lat:.1f} mm")
    if ap_v > ap_v_max:
        why.append(f"다가가기 칼 속도 {ap_v:.1f} cm/s")
    if ap_w > ap_w_max:
        why.append(f"다가가기 관절 속도 {ap_w:.1f} °/s")
    return {"ep": ep.name, "seed": m.get("seed"), "kind": m.get("kind"), "frames": len(st), "dart": m.get("dart"),
            "flipflop_frames": ff, "jump_max_deg": round(jump, 2), "ik_cut_up_max_mm": round(ik_cut, 2),
            "up_lat_mm": round(up_lat, 2), "ap_v_cm_s": round(ap_v, 1), "ap_w_deg_s": round(ap_w, 1),
            "loss_frac": m.get("loss_frac"), "keep": not why, "why": "; ".join(why)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("keep_dir")
    ap.add_argument("--jump_max", type=float, default=15.0)
    ap.add_argument("--ik_max", type=float, default=3.0)
    ap.add_argument("--up_lat_max", type=float, default=5.0)
    ap.add_argument("--per_kind", type=int, default=0)
    a = ap.parse_args()
    src, kd = Path(a.src).resolve(), Path(a.keep_dir)
    rows = [check(ep, a.jump_max, a.ik_max, a.up_lat_max) for ep in sorted(src.glob("ep*")) if (ep / "meta.json").exists()]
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
    for kind in sorted({str(r["kind"]) for r in rows}):
        R = [r for r in rows if str(r["kind"]) == kind]
        print(f"{kind}: {len(R)}판 중 남김 {sum(r['keep'] for r in R)}")
    for r in rows:
        if not r["keep"]:
            print("  뺌", r["ep"], r["kind"], "DART" if r["dart"] else "", r["why"])
    print(f"점검표 {src / 'qc.csv'}, 남긴 판 링크 {kd}/")


if __name__ == "__main__":
    main()
