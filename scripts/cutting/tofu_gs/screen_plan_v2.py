"""[12-09] 새 seed 를 GPU 로 만들기 전에 계획만(--plan_only, CPU) 풀어 관절 오감·튐·칼질 중 IK 오차가 없는 seed 를 고른다.

왜: 팔이 닿지 않는 공중 자세(칼 들기·옮기기·쉬기)에서 IK 가 두 풀이를 오가는 판은 qc_episodes.py 가 빼는데,
    두꺼운 판의 약 20 % 가 이렇게 빠져서, 모자란 판을 채울 seed 를 미리 골라 GPU 시간을 아낀다.
통과 기준(60 Hz 계획, qc_episodes.py 의 10 fps 기준보다 엄격): 오감 프레임 0, 한 프레임 관절 변화 ≤ --jump_max(기본 5°),
    밀기·톱질·흔들기 중 칼 자리 IK 오차 ≤ --ik_max(기본 3 mm).
사용: nice -n 19 ${PYTHON:-python3} scripts/cutting/tofu_gs/screen_plan_v2.py <첫 seed> <마지막 seed> <결과 csv> [--step 2]
"""
import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("s0", type=int)
    ap.add_argument("s1", type=int)
    ap.add_argument("out_csv")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--jump_max", type=float, default=5.0)
    ap.add_argument("--ik_max", type=float, default=3.0)
    ap.add_argument("--tmp", default="/tmp/screen_plan_v2")
    a = ap.parse_args()
    rows = []
    for sd in range(a.s0, a.s1 + 1, a.step):
        r = subprocess.run([str(HERE / "py.sh"), str(HERE / "gen_tofu_episode_v2.py"), "--out", f"{a.tmp}/ep{sd:04d}",
                            "--seed", str(sd), "--plan_only", "--arch", "cpu"], capture_output=True, text=True)
        js = [l for l in r.stdout.splitlines() if l.startswith("{")]
        if not js:
            rows.append({"seed": sd, "kind": "", "ok": False, "why": "plan_only 실패"})
            print(sd, "실패", r.stderr[-300:], flush=True)
            continue
        d = json.loads(js[-1])
        e = d["ik_err_max_mm_by_phase"]
        ik_cut = max([e.get(k, 0.0) for k in ("push", "saw", "rock")])
        why = []
        if d["q_nom_flipflop_frames"]:
            why.append(f"오감 {d['q_nom_flipflop_frames']}")
        if d["q_nom_jump_max_deg_60hz"] > a.jump_max:
            why.append(f"튐 {d['q_nom_jump_max_deg_60hz']}° ({d['q_nom_jump_phase']})")
        if ik_cut > a.ik_max:
            why.append(f"칼질 IK {ik_cut:.1f} mm")
        row = {"seed": sd, "kind": d["kind"], "ok": not why, "why": "; ".join(why),
               "flipflop_60hz": d["q_nom_flipflop_frames"], "jump_60hz_deg": d["q_nom_jump_max_deg_60hz"],
               "ik_cut_mm": round(ik_cut, 2)}
        rows.append(row)
        print(sd, d["kind"], "통과" if row["ok"] else "탈락 " + row["why"], flush=True)
    keys = ["seed", "kind", "ok", "why", "flipflop_60hz", "jump_60hz_deg", "ik_cut_mm"]
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r_ in rows:
            w.writerow({k: r_.get(k, "") for k in keys})
    ok = [r_["seed"] for r_ in rows if r_["ok"]]
    print("통과 seed:", " ".join(map(str, ok)), file=sys.stderr)


if __name__ == "__main__":
    main()
