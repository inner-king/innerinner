"""칼 접착 실험(2026-11-28): food_robot_episodes.py --task_kind cut_unstick 의 썰기 + 떼기 기록을 학습 에피소드 하나로 잇고, 받아들일 에피소드를 고른다.

계획: docs/plan_2026-11-28_adhesion_ablation.md 3절. numpy 만 쓰므로 어느 환경이든(cutsim·lerobot) 된다.

  # ① 잇기: 한 판(arm)의 실행 폴더들 → 이은 폴더(ep_<seed>.npz/.json + manifest.json)
  python scripts/cutting/adhesion_ablation/merge_episodes.py merge --src <실행 폴더> [<실행 폴더> …] --out <이은 폴더> [--cut_only]
  # ② 고르기: 여러 판의 이은 폴더에서 '모든 판에서 받아들인 seed'(짝 맞춤)의 앞 N 개 → 판마다 accepted.txt
  python scripts/cutting/adhesion_ablation/merge_episodes.py select --dirs <이은 폴더 A0> <이은 폴더 A1> [...] --n 100 [--no_pair]

잇는 법
- 썰기 ep_<seed>.npz(틱 110 안팎) 뒤에 떼기 unstick/ep_<seed>.npz(붙은 편이 있을 때만, 틱 60~120)를 붙인다. 두 기록 사이에는 물리 단계가 없다
  (썰기 끝 → 강체로 바꾸기·접착 이음 → 떼기 기록 시작 — food_robot_episodes.py), 그래서 손 상태·명령이 이어진다.
- 학습 행동 = 다음 틱 명령(팀원 변환기: cmd[i+1], 끝은 자기 자신) — 이으면 썰기 마지막 틱의 행동이 떼기 첫 틱 명령이 된다.
- --cut_only: 떼기를 붙이지 않음(대조 판 A1c — 같은 데이터에서 '떼기를 배운 효과'를 '붙은 편을 본 효과'와 가르기).

받아들임(manifest.json 의 accepted)
- 썰기 성공(전문가 판정: 칼 쥠·안 터짐·멈춤 0·계획 칼질 다·편 4장 떨어짐·칸별 두께 ±2 mm) 그리고
- 강체로 바꿀 때 칼에 붙인 편이 있으면 떼기 성공(모두 떨어져 도마 위). 붙인 편이 없으면 떼기는 따질 것 없음.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

KEYS = ("images_front", "images_wrist", "state", "cmd", "t", "tick_phase", "grip_cmd")


def seeds_in(src):
    return sorted(int(p.stem.split("_")[1]) for p in Path(src).glob("ep_*.json") if p.stem.count("_") == 1)


def merge_one(src, seed, out, cut_only=False):
    src = Path(src)
    cj = json.loads((src / f"ep_{seed:05d}.json").read_text())
    co = cj["outcome"]
    cz = np.load(src / f"ep_{seed:05d}.npz", allow_pickle=True)
    rig_f = src / f"ep_{seed:05d}_phys" / "rigid_pieces.json"
    rig = json.loads(rig_f.read_text()) if rig_f.exists() else None
    glued = list(rig.get("glued") or []) if rig else []
    uj_f, uz_f = src / "unstick" / f"ep_{seed:05d}.json", src / "unstick" / f"ep_{seed:05d}.npz"
    uo = json.loads(uj_f.read_text())["outcome"] if uj_f.exists() else None
    parts = [cz]
    if not cut_only and uo is not None and uz_f.exists():
        parts.append(np.load(uz_f, allow_pickle=True))
    arr = {}
    for k in KEYS:
        vs = [p[k] for p in parts if k in p.files]
        if len(vs) == len(parts):
            arr[k] = np.concatenate(vs, axis=0)
    arr["block"] = cz["block"]
    n_cut = int(len(cz["cmd"]))
    n_un = int(sum(len(p["cmd"]) for p in parts[1:]))
    arr["seg"] = np.array([0] * n_cut + [1] * n_un, np.int8)  # 0 = 썰기, 1 = 떼기(분석·오프라인 평가용, 학습 열 아님)
    why = []
    if not co.get("success"):
        why.append("cut_fail")
    if rig is None:
        why.append("no_rigid_record")
    if glued:
        if uo is None:
            why.append("glued_but_no_unstick")
        elif not uo.get("success"):
            why.append("unstick_fail")
    accepted = not why
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / f"ep_{seed:05d}.npz", **arr)
    summ = {"cut_success": bool(co.get("success")), "wet": co.get("wet"), "glued": len(glued), "glued_names": glued,
            "unstick_success": None if uo is None else bool(uo.get("success")), "unstick_detached": None if uo is None else uo.get("detached"),
            "taps": None if uo is None else max(0, len(uo.get("attached_hist") or []) - 1),  # 떼기 기록의 붙음 수 기록 = 들기 뒤 1 + 치기마다 1
            "ticks_cut": n_cut, "ticks_unstick": n_un, "slices_separated": co.get("slices_separated"), "thickness_ok": co.get("thickness_ok"),
            "max_force_n": co.get("max_force_n"), "stalls": co.get("stalls"), "shift_m": co.get("shift_m"), "yaw_deg": co.get("yaw_deg")}
    info = {"seed": seed, "mode": "merged_cut_unstick" if not cut_only else "merged_cut_only", "task": cj.get("task"), "veg": cj.get("veg"),
            "plan_mm": cj.get("plan_mm"), "look": cj.get("look"), "knife_in_eef": cj.get("knife_in_eef"), "src": str(src),
            "outcome": dict(summ, success=accepted, reject=why), "food_argv": cj.get("food_argv")}
    (out / f"ep_{seed:05d}.json").write_text(json.dumps(info, indent=1, default=float))
    return dict(seed=seed, accepted=accepted, reject=why, **summ)


def cmd_merge(a):
    rows, seen = [], set()
    for src in a.src:
        for s in seeds_in(src):
            if s in seen:
                print(f"  [경고] seed {s} 가 둘 이상의 실행 폴더에 있음 — 처음 것({src} 앞)만", flush=True)
                continue
            if not a.no_done_check and not (Path(src) / f"ep_{s:05d}.done").exists():
                print(f"  seed {s}: {src} 에 .done 없음(끊긴 에피소드) — 건너뜀", flush=True)
                continue
            seen.add(s)
            rows.append(merge_one(src, s, a.out, a.cut_only))
    rows.sort(key=lambda r: r["seed"])
    acc = [r for r in rows if r["accepted"]]
    man = {"out": str(a.out), "cut_only": bool(a.cut_only), "src": [str(s) for s in a.src], "n": len(rows), "accepted": len(acc),
           "reject_counts": {k: sum(k in r["reject"] for r in rows) for k in ("cut_fail", "no_rigid_record", "glued_but_no_unstick", "unstick_fail")},
           "glued_mean": round(float(np.mean([r["glued"] for r in rows])), 3) if rows else None,
           "frames_accepted": int(sum(r["ticks_cut"] + r["ticks_unstick"] for r in acc)), "episodes": rows}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "manifest.json").write_text(json.dumps(man, indent=1, default=float))
    print(json.dumps({k: v for k, v in man.items() if k != "episodes"}, ensure_ascii=False), flush=True)


def cmd_select(a):
    mans = [json.loads((Path(d) / "manifest.json").read_text()) for d in a.dirs]
    sets = [{r["seed"] for r in m["episodes"] if r["accepted"]} for m in mans]
    if a.no_pair:
        picks = [sorted(s)[: a.n] for s in sets]
    else:
        common = sorted(set.intersection(*sets)) if sets else []
        picks = [common[: a.n]] * len(sets)
    for d, s, pk in zip(a.dirs, sets, picks):
        p = Path(d) / "accepted.txt"
        p.write_text("\n".join(str((Path(d) / f"ep_{x:05d}.npz").resolve()) for x in pk) + "\n")
        print(f"{d}: 받아들임 {len(s)} → 고름 {len(pk)} ({'짝 맞춤' if not a.no_pair else '판마다'}), {p}", flush=True)
    if not a.no_pair and picks and len(picks[0]) < a.n:
        print(f"  [알림] 모든 판에서 받아들인 seed 가 {len(picks[0])} 개뿐(목표 {a.n}) — 데이터를 더 만들거나 --n 을 줄일 것", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--src", nargs="+", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--cut_only", action="store_true")
    m.add_argument("--no_done_check", action="store_true", help="11-28 앞 판(.done 표시 없음) 기록으로 시험할 때")
    s = sub.add_parser("select")
    s.add_argument("--dirs", nargs="+", required=True)
    s.add_argument("--n", type=int, default=100)
    s.add_argument("--no_pair", action="store_true")
    a = ap.parse_args()
    {"merge": cmd_merge, "select": cmd_select}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
