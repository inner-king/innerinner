"""Cosmos 학습 데이터용 입력 만들기·묶기(10-15, 로컬 cutsim 환경). Colab 노트북 cosmos_dataset_colab.ipynb 가 이 묶음을 쓴다.

export: 2판 시연마다 export_inputs.py 를 차례로 돌린다(같은 장면·같은 동작으로 물리를 다시 돌려 front 카메라 960×720 RGB·깊이·구분 영상,
        시연 하나 약 2~3분 — ep011 135프레임 168초). 끝난 시연(meta.json 프레임 수 = index 프레임 수, 칼질 두께가 저장값과 같음)은 건너뛰어
        끊겨도 다시 돌리면 이어진다. 시험 묶음 시연(11, 0, 36, 51)을 먼저 만들어, 나머지를 만드는 동안 Colab 시험 묶음을 돌릴 수 있다.
        GPU 하나에 시뮬을 여러 개 돌리지 않는다(CLAUDE.md) → 다른 GPU 계산 프로세스가 있으면 시작하지 않는다.
pack:   outputs/cosmos_dataset_upload/ 에 올릴 zip 을 만든다.
        - cosmos_ds_code.zip: Colab 도우미(cosmos_colab.py·cosmos_dataset.py·looks.py) + episodes.json(시연 목록·나눔·프레임·지시문)
        - cosmos_ds_inputs_pilot.zip: 시험 묶음 시연 4개
        - cosmos_ds_inputs_partNN.zip: 학습용 → 시험용 순서로 30개씩. 시연이 다 만들어진 묶음만 쓴다(한 번 쓴 묶음은 내용이 안 바뀜)
        시연마다 rgb·depth·seg mp4 + meta.json(약 2.6MB). seg_ids.npz·depth_m.npz 는 로컬 점검용이라 안 넣는다.

  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/dataset_inputs.py export [--sets train,held] [--eps 0,1] [--dry]
  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/dataset_inputs.py pack [--part_size 30]
"""
import argparse
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cosmos_dataset as DS  # noqa: E402

SRC = ROOT / "data/sim_demos/elrobot_cucumber_v2"
SPLITS = {"train": ROOT / "data/lerobot/elrobot_cucumber_v2/source_episodes.json",
          "held": ROOT / "data/lerobot/elrobot_cucumber_v2_held/source_episodes.json"}
IN_ROOT = ROOT / "data/cosmos"
UP = ROOT / "outputs/cosmos_dataset_upload"
PY = Path.home() / "miniconda3/envs/cutsim/bin/python"
FILES = ("rgb.mp4", "depth.mp4", "seg.mp4", "meta.json")
# 재실행 화면 vs 저장된 2판 화면(320×240) 평균 차이. 10-15: ep000·011·036 은 0.22~0.23(그림 압축 차이 수준), ep051 은 첫 조각이 떨어져
# 놓인 자세가 달라 최대 0.73(GPU 물리의 아주 작은 차이가 조각이 넘어지는 방향을 바꿈 — 추정). 이 값을 넘으면 알린다.
REPRO_WARN = 0.35
# 판(10-24): hand = 10-15 판(왼손 그림, 2판 그대로, data/cosmos) / nh = 손 없음 + 무광 껍질 + 학습 장면 72개(시도마다 가장 짧은·긴 오이 2개, ep011 은 남김)
VARIANTS = {"hand": dict(root="data/cosmos", up="outputs/cosmos_dataset_upload", args=[], tag="v2", hand=True),
            "nh": dict(root="data/cosmos_nh", up="outputs/cosmos_dataset_upload_nh", args=["--no_hand", "--matte"], tag="v2nh", hand=False,
                       subset="data/cosmos_nh/subset.json")}
V = VARIANTS["hand"]


def set_variant(name):
    global V, IN_ROOT, UP
    V = VARIANTS[name]
    IN_ROOT, UP = ROOT / V["root"], ROOT / V["up"]


def episodes():
    """{ep: 정보} — 2판 index + 나눔(학습용 = 2판 LeRobot 에 들어간 108개, 시험용 = 뺀 12개). 실패해 안 쓴 시연 6개는 없다."""
    rows = {json.loads(s)["episode"]: json.loads(s) for s in open(SRC / "index.jsonl")}
    out = {}
    for s, f in SPLITS.items():
        for ep in json.loads(f.read_text())["episodes"]:
            r = rows[ep]
            out[ep] = {"ep": ep, "set": s, "frames": r["frames"], "fps": 25.0, "task": r["task"], "diagonal": bool(r["diagonal"]),
                       "length": r["length"], "trial": r["trial"], "slices_mm": r["slices_mm"]}
    if V.get("subset"):
        keep = set(json.loads((ROOT / V["subset"]).read_text())["episodes"])
        out = {ep: v for ep, v in out.items() if ep in keep}
    return out


def order(eps):
    """만드는 순서: 시험 묶음 → 학습용 → 시험용."""
    pil = DS.pilot_eps(eps)
    rest = [ep for s in ("train", "held") for ep in sorted(e for e, v in eps.items() if v["set"] == s) if ep not in pil]
    return pil + rest


def complete(ep, info):
    d = IN_ROOT / f"ep{ep:03d}"
    if not all((d / f).exists() for f in FILES) or not (d / "seg_ids.npz").exists():
        return False, "파일 없음"
    m = json.loads((d / "meta.json").read_text())
    if m.get("frames") != info["frames"] or m.get("look", "photo") != "photo":
        return False, f"프레임 {m.get('frames')} ≠ {info['frames']} 또는 보정 전 겉모습"
    if m.get("hand", True) != V["hand"]:
        return False, f"손 그림 {m.get('hand', True)} ≠ 이 판({V['hand']})"
    if m.get("slices_mm_now") != info["slices_mm"]:
        return False, f"칼질 두께 {m.get('slices_mm_now')} ≠ 저장 {info['slices_mm']}"
    return True, m


def gpu_busy(min_mib=256):
    """GPU 를 min_mib 이상 쓰는 계산 프로세스. 그보다 작은 것(10-24: Unity 에디터 에셋 작업 프로세스 12MiB)은 시뮬이 아니라 알리기만 한다."""
    q = subprocess.run("nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader,nounits",
                       shell=True, text=True, capture_output=True)
    rows = [[c.strip() for c in x.split(",")] for x in q.stdout.strip().splitlines() if x.strip()]
    small = [r for r in rows if r[-1].isdigit() and int(r[-1]) < min_mib]
    if small:
        print(f"GPU 의 작은 프로세스는 넘어감(<{min_mib}MiB): {small}", flush=True)
    return [", ".join(r) for r in rows if r not in small]


def cmd_export(args):
    eps = episodes()
    want = order(eps)
    if args.sets:
        want = [ep for ep in want if eps[ep]["set"] in args.sets.split(",") or ep in DS.pilot_eps(eps)]
    if args.eps:
        want = [int(x) for x in args.eps.split(",")]
    todo = [ep for ep in want if not complete(ep, eps[ep])[0]]
    frames = sum(eps[ep]["frames"] for ep in todo)
    print(f"시연 {len(want)}개 중 만들 것 {len(todo)}개({frames}프레임, 예상 약 {frames * 1.25 / 3600:.1f}시간 — ep011 실측 1.24초/프레임)", flush=True)
    if args.dry or not todo:
        print("만들 것:", todo)
        return
    busy = gpu_busy()
    if busy:
        raise SystemExit(f"GPU 에 다른 계산 프로세스가 있습니다(CLAUDE.md: 시뮬은 하나씩): {busy}")
    logd = UP.parent / "cosmos_dataset_inputs_logs"
    logd.mkdir(parents=True, exist_ok=True)
    t0, done, bad = time.time(), 0, []
    for i, ep in enumerate(todo):
        t1 = time.time()
        with open(logd / f"export_ep{ep:03d}.log", "w") as log:
            r = subprocess.run([str(PY), str(HERE / "export_inputs.py"), "--ep", str(ep), "--out", str(IN_ROOT / f"ep{ep:03d}"), *V["args"]],
                               cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        ok, m = complete(ep, eps[ep])
        if r.returncode == 0 and ok:
            done += 1
            rep = m["repro_mean_abs_255"]
            note = f"재현 차이 {rep['mean']}/255(최대 {rep['max']}), 그림 어긋남 {m['render_mismatch']}"
            if rep["max"] > REPRO_WARN:
                note += (f" ⚠️ 저장된 2판 화면과 조금 다름(10-15 ep051: 떨어진 첫 조각의 자세만 달랐음 — 칼질 두께·관절·동작은 같음)."
                         " 학습 짝은 그대로 쓸 수 있다")
        else:
            bad.append(ep)
            note = f"실패(종료 코드 {r.returncode}, {m if not ok else ''}) — 로그 {logd / f'export_ep{ep:03d}.log'}"
        el = time.time() - t0
        left = el / (i + 1) * (len(todo) - i - 1)
        print(f"[{el / 60:6.1f}분] ep{ep:03d} ({eps[ep]['set']}, {eps[ep]['frames']}f) {time.time() - t1:.0f}s {note} · 남은 {len(todo) - i - 1}개 약 {left / 3600:.1f}시간",
              flush=True)
    print(f"끝: {done}개 만듦, 실패 {bad}, {(time.time() - t0) / 3600:.2f}시간")
    summary_write(eps)


def summary_write(eps):
    """data/cosmos/export_summary.json: 시연마다 다 만들었는지·재현 차이·그림 어긋남. 재현 차이가 큰 시연 목록을 따로."""
    rows = {}
    for ep in order(eps):
        ok, m = complete(ep, eps[ep])
        rows[ep] = {"complete": ok} | ({"repro": m["repro_mean_abs_255"], "render_mismatch": m["render_mismatch"]} if ok else {"why": m})
    warn = [ep for ep, r in rows.items() if r.get("repro", {}).get("max", 0) > REPRO_WARN]
    (IN_ROOT / "export_summary.json").write_text(json.dumps({"repro_warn": warn, "episodes": rows}, indent=1, ensure_ascii=False))
    print(f"다 만든 시연 {sum(r['complete'] for r in rows.values())}/{len(rows)}, 재현 차이 {REPRO_WARN} 넘는 시연 {warn} → {IN_ROOT / 'export_summary.json'}")


def cmd_pack(args):
    eps = episodes()
    UP.mkdir(parents=True, exist_ok=True)
    meta = {"source": str(SRC.relative_to(ROOT)), "tag": V["tag"], "hand": V["hand"], "made": time.strftime("%Y-%m-%d %H:%M"),
            "episodes": [eps[ep] for ep in sorted(eps)]}
    (UP / "episodes.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    with zipfile.ZipFile(UP / "cosmos_ds_code.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in ("cosmos_colab.py", "cosmos_dataset.py", "looks.py"):
            z.write(HERE / f, f)
        z.write(UP / "episodes.json", "episodes.json")
    print(f"cosmos_ds_code.zip: 도우미 3개 + episodes.json(시연 {len(eps)}개)")
    nb = HERE / "cosmos_dataset_colab.ipynb"
    if nb.exists():
        (UP / nb.name).write_bytes(nb.read_bytes())
    ok = {ep for ep in eps if complete(ep, eps[ep])[0]}
    groups = [("pilot", DS.pilot_eps(eps))]
    rest = [ep for ep in order(eps) if ep not in groups[0][1]]
    groups += [(f"part{i // args.part_size + 1:02d}", rest[i:i + args.part_size]) for i in range(0, len(rest), args.part_size)]
    for name, members in groups:
        f = UP / f"cosmos_ds_inputs_{name}.zip"
        missing = [ep for ep in members if ep not in ok]
        if missing:
            print(f"{f.name}: 아직 안 만든 시연 {len(missing)}개({missing[:8]}…) → 건너뜀")
            continue
        if f.exists() and json.loads(zipfile.ZipFile(f).read("members.json")) == members:
            print(f"{f.name}: 이미 있음({len(members)}개, {f.stat().st_size / 1e6:.0f}MB)")
            continue
        with zipfile.ZipFile(f, "w", zipfile.ZIP_STORED) as z:          # mp4 는 이미 압축돼 있어 그대로 담는다
            for ep in members:
                for x in FILES:
                    z.write(IN_ROOT / f"ep{ep:03d}" / x, f"ep{ep:03d}/{x}")
            z.writestr("members.json", json.dumps(members))
        print(f"{f.name}: 시연 {len(members)}개, {f.stat().st_size / 1e6:.0f}MB 새로 씀")
    drv = "dataset_inputs" if V["hand"] else "dataset_inputs_nh"
    print(f"\n올릴 곳: Drive 내 드라이브/cutting-vla/cosmos/{drv}/ ← {UP} 의 cosmos_ds_*.zip (+ 노트북 cosmos_dataset_colab.ipynb)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(VARIANTS), default="hand", help="nh = 손 없음 + 무광 + 학습 장면 72개(10-24)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--sets", default="train,held")
    e.add_argument("--eps", default="", help="이 시연만(쉼표)")
    e.add_argument("--dry", action="store_true", help="만들 목록만 보기")
    p = sub.add_parser("pack")
    p.add_argument("--part_size", type=int, default=30)
    args = ap.parse_args()
    set_variant(args.variant)
    {"export": cmd_export, "pack": cmd_pack}[args.cmd](args)


if __name__ == "__main__":
    main()
