"""[12-09 밤] Warp(w1) 생성 전 사전 점검: seed 마다 생성기를 --plan_only(CPU, 물리·그림 없음)로 돌려 계획 관절만 보고
qc_episodes_v3.py 와 같은 기준(관절 오감 0, 튐 ≤ 15°, 칼질·up IK 오차 ≤ 3 mm, up 절단면 이탈 ≤ 5 mm, 다가가기 ≤ 12 cm/s·45 °/s)으로
통과할 seed 만 고른다 → GPU 로 만들고 나서 버리는 판을 줄임.
사용: ${PYTHON:-python3} scripts/cutting/tofu_warp/prescreen_w.py --s0 100 --s1 199 --jobs 4 --out data/tofu_warp/prescreen.csv
"""
import argparse
import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CUT = ("push", "saw", "rock", "up")


def one(seed, tmp):
    r = subprocess.run([str(ROOT / "${PYTHON:-python3}"), str(ROOT / "scripts/cutting/tofu_warp/gen_tofu_episode_w.py"), "--out", f"{tmp}/ep{seed:04d}",
                        "--seed", str(seed), "--plan_only"], capture_output=True, text=True)
    js = None
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith("{"):
            js = json.loads(line)
            break
    if js is None:
        return {"seed": seed, "kind": "thin" if seed % 2 else "thick", "keep": False, "why": "계획 실패: " + (r.stderr.strip().splitlines() or ["?"])[-1][:120]}
    ik = max([v for k, v in js["ik_err_max_mm_by_phase"].items() if k in CUT] or [0.0])
    ap = js.get("approach") or {}
    why = []
    if js["qc_ff10"]:
        why.append(f"관절 오감 {js['qc_ff10']}")
    if js["qc_jump10_deg"] > 15:
        why.append(f"관절 튐 {js['qc_jump10_deg']}")
    if ik > 3.0:
        why.append(f"IK {ik:.1f} mm")
    if abs(js["up_blade_plane_drift_mm"]) > 5.0:
        why.append(f"up 이탈 {js['up_blade_plane_drift_mm']}")
    if (ap.get("descend_vmax_cm_s") or 0) > 12 or (ap.get("ap_wmax_deg_s") or 0) > 45:
        why.append("다가가기 빠름")
    return {"seed": seed, "kind": js["kind"], "sec": js["sec"], "jump10": js["qc_jump10_deg"], "ik_cut_mm": round(ik, 2),
            "up_drift_mm": js["up_blade_plane_drift_mm"], "thick_cm": js["thick_real_cm"], "hold_cm": js["hold_cm"],
            "keep": not why, "why": "; ".join(why)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--s0", type=int, required=True)
    ap.add_argument("--s1", type=int, required=True)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tmp = Path("/tmp/claude-1000/prescreen_w")
    tmp.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(lambda s: one(s, tmp), range(a.s0, a.s1 + 1)))
    keys = sorted({k for r in rows for k in r}, key=lambda k: ["seed", "kind", "keep", "why", "sec"].index(k) if k in ("seed", "kind", "keep", "why", "sec") else 9)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    for kind in ("thick", "thin"):
        R = [r for r in rows if r["kind"] == kind]
        ok = [r["seed"] for r in R if r["keep"]]
        print(f"{kind}: {len(R)} 중 통과 {len(ok)} → {ok}")
        print(f"   평균 길이 {sum(r.get('sec', 0) for r in R if r['keep']) / max(len(ok), 1):.1f} 초")
    for r in rows:
        if not r["keep"]:
            print("  뺌", r["seed"], r["kind"], r["why"])


if __name__ == "__main__":
    main()
