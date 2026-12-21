"""[12-10] Colab 일꾼: 감자·돼지 에피소드를 seed 목록대로 차례로 만들고, 판마다 tar 로 묶어 Drive 에 올린다 (reports/92).
시뮬 파이썬(/content/simvenv)으로 돈다. food_colab.gen() 이 띄운다.
  - 판 하나 = 생성기 프로세스 하나(실패가 다음 판으로 번지지 않게). 이미 Drive 에 있는 판은 건너뛴다(이어 하기).
  - 진행 기록: Drive logs/<일꾼 이름>.log 한 줄씩, status/<일꾼 이름>.json(마지막 판·평균 시간).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--food", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--root", default="/content/food")
    ap.add_argument("--out", default="/content/food_eps")
    ap.add_argument("--drive", default="/content/drive/MyDrive/colab_food")
    ap.add_argument("--name", default="w")
    ap.add_argument("--extra", default="", help="생성기에 더 줄 인자(한 줄)")
    ap.add_argument("--timeout", type=int, default=4 * 3600)
    a = ap.parse_args()
    root, drive = Path(a.root), Path(a.drive)
    out = Path(a.out) / a.food
    out.mkdir(parents=True, exist_ok=True)
    dst_dir = drive / "episodes" / a.food
    dst_dir.mkdir(parents=True, exist_ok=True)
    (drive / "logs").mkdir(parents=True, exist_ok=True)
    (drive / "status").mkdir(parents=True, exist_ok=True)
    logf = drive / "logs" / f"{a.name}.log"
    gpu = subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, capture_output=True, text=True).stdout.strip()
    done, walls = [], []

    def log(msg):
        line = f"[{time.strftime('%m-%d %H:%M:%S')}] [{a.name}] {msg}"
        print(line, flush=True)
        with open(logf, "a") as fh:
            fh.write(line + "\n")

    log(f"시작: {a.food} seed {a.seeds} | GPU {gpu} | 인자 '{a.extra}'")
    for seed in a.seeds:
        dst = dst_dir / f"ep{seed:04d}.tar"
        if dst.exists():
            log(f"seed {seed}: Drive 에 있음 → 건너뜀")
            continue
        ep = out / f"ep{seed:04d}"
        shutil.rmtree(ep, ignore_errors=True)
        cmd = [sys.executable, str(root / "scripts/cutting/food_warp/gen_food_episode_w.py"), "--food", a.food, "--out", str(ep),
               "--seed", str(seed)] + a.extra.split()
        t0 = time.time()
        ep.mkdir(parents=True, exist_ok=True)
        prog = drive / "progress"
        prog.mkdir(parents=True, exist_ok=True)
        stop_evt = threading.Event()

        def watch(ep=ep, seed=seed, t0=t0):   # 2분마다 지금 판 기록 끝 두 줄을 Drive progress/<일꾼>.txt 로(긴 감자 판 진행 보기)
            while not stop_evt.wait(120):
                try:
                    tail_ = [ln for ln in (ep / "gen.log").read_text(errors="ignore").splitlines() if "Warning" not in ln][-2:]
                    (prog / f"{a.name}.txt").write_text(f"{time.strftime('%m-%d %H:%M:%S')} seed {seed} {(time.time() - t0) / 60:.1f}분\n"
                                                         + "\n".join(tail_) + "\n")
                except Exception:  # noqa: BLE001
                    pass
        th = threading.Thread(target=watch, daemon=True)
        th.start()
        with open(ep / "gen.log", "w") as lf:
            try:
                r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, timeout=a.timeout, cwd=str(root))
                rc = r.returncode
            except subprocess.TimeoutExpired:
                rc = "timeout"
        stop_evt.set()
        wall = time.time() - t0
        stages = [s for s in ("slice", "julienne") if (ep / s / "meta.json").exists()]
        info = {}
        for s in stages:
            m = json.loads((ep / s / "meta.json").read_text())
            info[s] = dict(frames=m.get("frames"), cuts=(m.get("warp") or {}).get("cuts"), pieces=len(m.get("pieces_end") or []))
        tail = (ep / "gen.log").read_text(errors="ignore").splitlines()[-3:]
        if rc == 0 and stages:
            tmp = dst_dir / f".ep{seed:04d}.tar.part"
            with tarfile.open(tmp, "w") as t:
                t.add(ep, arcname=f"ep{seed:04d}")
            os.replace(tmp, dst)
            done.append(seed)
            walls.append(wall)
            log(f"seed {seed}: 끝 {wall / 60:.1f} 분 {info} → {dst.name} ({dst.stat().st_size / 1e6:.0f} MB)")
            shutil.rmtree(ep, ignore_errors=True)
        else:
            fail = drive / "failed" / a.food
            fail.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ep / "gen.log", fail / f"ep{seed:04d}.log")
            log(f"seed {seed}: 실패 rc={rc} {wall / 60:.1f} 분 {info} | {tail}")
        st = dict(name=a.name, gpu=gpu, food=a.food, seeds=a.seeds, done=done, last=seed, mean_min=round(sum(walls) / max(len(walls), 1) / 60, 2),
                  t=time.strftime("%m-%d %H:%M:%S"))
        (drive / "status" / f"{a.name}.json").write_text(json.dumps(st, ensure_ascii=False))
    log(f"끝: {len(done)}/{len(a.seeds)} 판")


if __name__ == "__main__":
    main()
