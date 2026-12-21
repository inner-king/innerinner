"""[12-09 밤] Warp(w1) 두부 에피소드 품질 거르기 → 남길 판 링크 폴더 + qc.csv.
qc_episodes_v3.py 기준(관절 오감·튐·칼질 IK 오차·up 절단면 이탈·다가가기 속도)에 물리 기준을 더함:
  ⑥ 칼질 면마다 끝까지 썰림(warp.cut_complete 모두 True) ⑦ 물리 경고 없음 ⑧ 프레임 수 = 계획대로(중간에 끊기지 않음)
  ⑨ 칼질 면 이탈(칼날이 begin_cut 면에서 벗어난 최대 거리) ≤ 6.5 mm(12-10 02:15, 5 → 6.5) ⑩ 새 칼질 시작 규칙(12-09 23:04 뒤) 판만
  ⑪ 얇게 판은 가를 조각 고르기(12-09 23:38 뒤, warp.cut_only 있음) 판만 ⑫ 마지막 빼 올리기(up) 전에 벽 띠에 안 들어감(12-10 01:15 넓힘)
사용: ${PYTHON:-python3} scripts/cutting/tofu_warp/qc_episodes_w.py <에피소드 폴더> <남길 판 링크 폴더> [--hold_out 900,901]
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tofu_gs"))
from qc_episodes_v3 import check  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("keep_dir")
    ap.add_argument("--hold_out", default="", help="쉼표로 seed — 학습에서 뺄 판")
    a = ap.parse_args()
    src, kd = Path(a.src).resolve(), Path(a.keep_dir)
    held = {int(s) for s in a.hold_out.split(",") if s.strip()}
    rows = []
    for ep in sorted(src.glob("ep*")):
        if not (ep / "meta.json").exists():
            continue
        r = check(ep)
        m = json.load(open(ep / "meta.json"))
        w = m.get("warp") or {}
        cc = w.get("cut_complete") or []
        why = [r["why"]] if r["why"] else []
        if not cc or not all(cc):
            why.append(f"덜 썰림 {cc}")
        pdev = w.get("plane_dev_mm") or []
        if pdev and max(pdev) > 6.5:   # [12-10 02:15] 5.0 → 6.5: 흔들림 없는 계획 관절도 IK 한계로 최대 약 5 mm(seed 110), DART 가 1 mm 남짓 더함
            why.append(f"칼질 면 이탈 {max(pdev):.1f} mm")
        if m.get("cut_rule") is None:
            why.append("옛 칼질 시작 규칙")
        if m.get("kind") == "thin" and "cut_only" not in w:
            why.append("가를 조각 고르기 전(붙은 편이 둘째 칼질에 갈림, 12-09 23:38 전 얇게 판)")
        if float(w.get("max_straddle_frac") or 0) > 0.08:
            why.append(f"칼 관통 {w['max_straddle_n']}입자({float(w.get('max_straddle_frac') or 0) * 100:.1f}%)")
        st_ = [json.loads(l) for l in open(ep / "states.jsonl")]
        band = 4.5 * float(m.get("dx_mm_real", 2.5))
        # [12-10 01:15] 마지막 빼 올리기(up) 앞까지만 본다: 붙은 편이 마지막 빼 올리기·쉬기에서 칼을 따라 옆·위 6 cm 넘게 가 벽 띠에
        # 닿는 판(얇게 다시 썰기 판)은 칼질이 다 끝난 뒤 마지막 1초 남짓만 편 밑동이 칼을 덜 따라가 보인다(seed 113 화면 확인) → 학습에 쓴다.
        ups = [x["phase"] for x in st_ if x["phase"].startswith("up")]
        i_end = next((k for k, x in enumerate(st_) if ups and x["phase"] == ups[-1]), len(st_))
        gaps = [x["extent"]["wall_gap_mm"] for x in st_[:i_end] if "extent" in x]
        gap_min = min(gaps) if gaps else None
        if gap_min is not None and gap_min < band:
            why.append(f"마지막 빼 올리기 전 벽 띠 {gap_min:.1f} mm")
        other = [x_ for x_ in (w.get("warnings") or []) if "wall band" not in x_]
        if other or (w.get("warnings") and gap_min is None):
            why.append(f"물리 경고 {w['warnings']}")
        n_img = len(list((ep / "top").glob("*.jpg")))
        if n_img != r["frames"]:
            why.append(f"그림 {n_img} ≠ 프레임 {r['frames']}")
        if m.get("seed") in held:
            why.append("시험용으로 뺌")
        r.update(plane_dev_mm=pdev, wall_gap_min_mm=gap_min, cut_complete=cc, pieces=w.get("n_pieces"),
                 max_straddle_n=int(w.get("max_straddle_n") or 0),
                 stuck_end=m.get("stuck_end"), stuck_after_pass=m.get("stuck_after_pass"),
                 hold_cm=(m.get("adhesion") or {}).get("hold_real_cm"), wall_s=(m.get("time_s") or {}).get("wall"),
                 keep=not why, why="; ".join(why))
        rows.append(r)
    kd.mkdir(parents=True, exist_ok=True)
    for old in kd.glob("ep*"):
        if old.is_symlink():
            old.unlink()
    for r in rows:
        if r["keep"]:
            os.symlink(src / r["ep"], kd / r["ep"])
    with open(src / "qc.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for kind in sorted({str(r["kind"]) for r in rows}):
        R = [r for r in rows if str(r["kind"]) == kind]
        K = [r for r in R if r["keep"]]
        print(f"{kind}: {len(R)}판 중 남김 {len(K)}, 프레임 합 {sum(r['frames'] for r in K)}")
    thin = [r for r in rows if r["kind"] == "thin" and r["keep"] and r["stuck_after_pass"]]
    if thin:
        first = sum(1 for r in thin if r["stuck_after_pass"][0][0] > 0.5)
        print(f"얇게 첫 편이 칼에 붙어 올라감(첫 칼질 뒤 편 0 입자 50 % 넘게 윗면 위): {first}/{len(thin)}")
    for r in rows:
        if not r["keep"]:
            print("  뺌", r["ep"], r["kind"], r["why"])
    print(f"점검표 {src / 'qc.csv'}, 남긴 판 링크 {kd}/")


if __name__ == "__main__":
    main()
