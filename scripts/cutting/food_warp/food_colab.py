"""[12-10] Colab 에서 감자·생 돼지 썰기 데이터를 만들고 SmolVLA 로 학습하는 도우미 (reports/92, 계획 docs/plan_2026-12-10_potato_pork_colab.md).
노트북 셀에서:  exec(open('/content/drive/MyDrive/colab_food/code/food_colab.py').read())  (또는 import)
  check()                         # GPU·CPU·디스크
  setup()                         # 시뮬 환경(/content/simvenv: 파이썬 3.11, torch 2.7 cu128, warp 1.19, gsplat 1.5.3, mujoco) + 꾸러미 풀기 + 솔버 자리
  bench('potato', 900)            # 한 판을 앞에서 돌려 시간 재기(결과 Drive bench/)
  gen('potato', range(0, 40), nproc=2)   # 뒤에서 일꾼 nproc 개(판마다 프로세스) → Drive episodes/<재료>/ep<seed>.tar
  status()                        # Drive 기록 끝부분·판 수
  stop_gen()                      # 일꾼 멈춤
  install_lerobot(); convert('potato_v1', ['potato']); train('potato_v1', steps=20000)   # 학습(뒤에서, 체크포인트 Drive runs/)
  finish()                        # 런타임 반납
Drive: colab_food/{code/, sim/food_sim.tar, episodes/, logs/, status/, failed/, bench/, lerobot/, runs/}
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

DRIVE = Path(os.environ.get("FOOD_DRIVE", "/content/drive/MyDrive/colab_food"))
ROOTV = Path("/content/food")            # 꾸러미(저장소 꼴)
SIMV = Path("/content/simvenv")
SPY = SIMV / "bin" / "python"
VENV = Path("/content/venv")             # lerobot
LPY = VENV / "bin" / "python"
EPS = Path("/content/food_eps")
DATA = Path("/content/food_data")
RUNS = Path("/content/food_runs")
SOLVER_DST = Path(os.environ.get("SIMFOUNDRY_ROOT", "/content/simfoundry"))
RENAME = '{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
_W = {"procs": [], "train": None, "sync": None}


def _gpu():
    r = subprocess.run("nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv,noheader", shell=True, capture_output=True, text=True)
    return r.stdout.strip()


def worker_name():
    import socket
    g = _gpu().split(",")[0].replace("NVIDIA", "").strip().replace(" ", "")
    return os.environ.get("FOOD_WORKER") or f"{(g[:10] or 'cpu')}_{socket.gethostname()[-6:]}"


def log(msg):
    line = f"[{time.strftime('%m-%d %H:%M:%S')}] [{worker_name()}] {msg}"
    print(line, flush=True)
    try:
        (DRIVE / "logs").mkdir(parents=True, exist_ok=True)
        with open(DRIVE / "logs" / "notebook.log", "a") as fh:
            fh.write(line + "\n")
    except Exception:  # noqa: BLE001
        pass


def sh(cmd, check=True, env=None, quiet=False, cwd=None):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, env=env, cwd=cwd)
    if not quiet and r.stdout.strip():
        print(r.stdout.strip()[-3000:], flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"실패({r.returncode}): {cmd}\n{r.stderr[-3000:]}")
    return r


def check():
    disk = shutil.disk_usage("/content")
    info = {"gpu": _gpu() or "없음", "cpus": os.cpu_count(), "disk_free_gb": round(disk.free / 1e9, 1), "drive_ok": DRIVE.exists(),
            "worker": worker_name()}
    try:
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, 1)
    except Exception:  # noqa: BLE001
        pass
    man = DRIVE / "code" / "manifest.json"
    if man.exists():
        info["upload"] = json.loads(man.read_text()).get("uploaded_at")
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)
    return info


# ---------------------------------------------------------------- 시뮬 환경·꾸러미

def sim_env():
    env = dict(os.environ)
    cap = (_gpu().split(",")[-1].strip() or "8.9") if _gpu() else "8.9"
    cuda = "/usr/local/cuda"
    env.update(CUDA_HOME=cuda, PATH=f"{SIMV}/bin:{cuda}/bin:" + env.get("PATH", ""), TORCH_CUDA_ARCH_LIST=env.get("TORCH_CUDA_ARCH_LIST", cap),
               MAX_JOBS="8", PYTHONUNBUFFERED="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    return env


def install_sim_env(force=False):
    t0 = time.time()
    test = "import torch, warp, gsplat, mujoco, cv2, scipy; print(torch.__version__, warp.__version__, gsplat.__version__, mujoco.__version__)"
    if SPY.exists() and not force:
        r = sh([str(SPY), "-c", test], check=False, quiet=True)
        if r.returncode == 0:
            log(f"시뮬 환경 있음: {r.stdout.strip().splitlines()[-1]}")
            return
    if shutil.which("uv") is None:
        sh(f"{sys.executable} -m pip install -q uv")
    shutil.rmtree(SIMV, ignore_errors=True)
    sh(f"uv venv {SIMV} --python 3.11 --seed -q", quiet=True)
    sh(f"uv pip install --python {SPY} -q torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128")
    sh(f"uv pip install --python {SPY} -q numpy==1.26.4 warp-lang==1.19.0 gsplat==1.5.3 mujoco==4.1.0 opencv-python-headless==4.11.0.86 "
       f"scipy pillow jaxtyping rich ninja imageio plyfile trimesh")
    log(f"시뮬 환경 설치 {time.time() - t0:.0f}초")
    code = ("import torch, time; t=time.time(); from gsplat import rasterization; d='cuda';"
            "m=torch.rand(100,3,device=d)+torch.tensor([0,0,2.0],device=d); q=torch.zeros(100,4,device=d); q[:,0]=1;"
            "img,al,_=rasterization(m,q,torch.full((100,3),0.01,device=d),torch.ones(100,device=d),torch.rand(100,3,device=d),"
            "torch.eye(4,device=d)[None],torch.tensor([[[100.,0,32],[0,100.,32],[0,0,1]]],device=d),64,64);"
            "print('gsplat OK', tuple(img.shape), round(time.time()-t), 's')")
    r = sh([str(SPY), "-c", code], env=sim_env(), check=False, quiet=True)
    log((r.stdout.strip().splitlines() or ["gsplat 실패: " + r.stderr[-2000:]])[-1])
    r = sh([str(SPY), "-c", "import warp as wp; wp.init(); print('warp', wp.__version__, wp.get_cuda_device_count(), 'GPU')"], env=sim_env(),
           check=False, quiet=True)
    log((r.stdout.strip().splitlines() or ["warp 실패: " + r.stderr[-1500:]])[-1])


def restore_sim(force=False):
    tar = DRIVE / "sim" / "food_sim.tar"
    if force or not (ROOTV / "sim_manifest.json").exists():
        shutil.rmtree(ROOTV, ignore_errors=True)
        ROOTV.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tar) as t:
            t.extractall(ROOTV, filter="data")
    shutil.rmtree(SOLVER_DST, ignore_errors=True)
    SOLVER_DST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOTV / "simfoundry", SOLVER_DST)
    man = json.loads((ROOTV / "sim_manifest.json").read_text())
    log(f"꾸러미 풂: 올린 때 {man.get('uploaded_at')}, 솔버 → {SOLVER_DST}")
    return man


def update_code():
    """Drive code/ 의 최신 생성기 파일만 꾸러미 위에 덮어씀(코드 고친 뒤 꾸러미 전체를 다시 안 받으려고)."""
    src = DRIVE / "code" / "food_warp"
    if src.exists():
        dst = ROOTV / "scripts" / "food_warp"
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.py"):
            shutil.copy2(f, dst / f.name)
        log(f"생성기 코드 갱신: {sorted(p.name for p in src.glob('*.py'))}")


def setup(force=False):
    install_sim_env(force)
    restore_sim(force)
    update_code()
    r = sh([str(SPY), str(ROOTV / "scripts/cutting/food_warp/gen_food_episode_w.py"), "--food", "pork", "--out", "/tmp/plan_test", "--seed", "0",
            "--plan_only"], env=sim_env(), check=False, quiet=True, cwd=str(ROOTV))
    log("계획 시험: " + ((r.stdout.strip().splitlines() or ["실패: " + r.stderr[-1500:]])[-1])[:400])


# ---------------------------------------------------------------- 생성

def bench(food="potato", seed=900, extra="", timeout=4 * 3600):
    """한 판을 앞에서 돌림(진행이 셀에 보임). 결과는 Drive bench/<재료>_<seed>.tar(그림 포함)."""
    update_code()
    out = EPS / "bench" / f"{food}_{seed}"
    shutil.rmtree(out, ignore_errors=True)
    cmd = [str(SPY), str(ROOTV / "scripts/cutting/food_warp/gen_food_episode_w.py"), "--food", food, "--out", str(out), "--seed", str(seed)] + extra.split()
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=sim_env(), cwd=str(ROOTV))
    lines = []
    for ln in p.stdout:
        lines.append(ln)
        if any(k in ln for k in ("[f1", "계획", "프레임", "쌓기", "!!", "Error", "error", "Traceback", "{")) and "Warning" not in ln:
            print(ln.rstrip()[:300], flush=True)
    p.wait(timeout=timeout)
    wall = time.time() - t0
    (out / "gen.log").write_text("".join(lines))
    (DRIVE / "bench").mkdir(parents=True, exist_ok=True)
    with tarfile.open(DRIVE / "bench" / f"{food}_{seed}.tar", "w") as t:
        t.add(out, arcname=f"{food}_{seed}")
    log(f"bench {food} seed {seed}: rc {p.returncode}, {wall / 60:.1f} 분, GPU {_gpu()}")
    return wall


def gen(food, seeds, nproc=2, extra="", name=None):
    """seed 를 nproc 개 일꾼에 번갈아 나눠 뒤에서 생성. 셀이 끝나도 계속 돈다."""
    update_code()
    seeds = list(seeds)
    base = name or worker_name()
    EPS.mkdir(parents=True, exist_ok=True)
    for k in range(nproc):
        part = seeds[k::nproc]
        if not part:
            continue
        nm = f"{base}_{food}_{k}"
        cmd = [str(SPY), str(ROOTV / "scripts/cutting/food_warp/gen_worker.py"), "--food", food, "--seeds", *map(str, part), "--name", nm,
               "--root", str(ROOTV), "--out", str(EPS), "--drive", str(DRIVE), "--extra", extra]
        fh = open(EPS / f"{nm}.out", "a")
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=sim_env(), cwd=str(ROOTV), start_new_session=True)
        _W["procs"].append((nm, p))
        log(f"일꾼 {nm} 시작 pid {p.pid}: seed {part}")


def status(n=12):
    for f in sorted((DRIVE / "logs").glob("*.log")):
        lines = f.read_text(errors="ignore").splitlines()
        print(f"== {f.name} ({len(lines)}줄)")
        print("\n".join(lines[-n:]))
    for food_dir in sorted((DRIVE / "episodes").glob("*")):
        print(f"{food_dir.name}: {len(list(food_dir.glob('ep*.tar')))} 판")
    print("살아 있는 일꾼:", [(nm, p.pid) for nm, p in _W["procs"] if p.poll() is None])


def stop_gen():
    for nm, p in _W["procs"]:
        if p.poll() is None:
            os.killpg(p.pid, 15)
            log(f"일꾼 {nm} 멈춤")


def serve(poll=60, hours=24):
    """'모두 실행'용: Drive jobs/<일꾼 이름>.json 을 기다렸다가 일을 한다(로컬에서 rclone 으로 일 파일을 써 줌).
    일 파일 꼴: {"food": "potato", "seeds": [0, 2, 4], "nproc": 2, "extra": ""}  또는  {"bench": "potato", "seed": 900}
    받은 일 파일은 .taken 으로 이름을 바꾼다. 이 셀은 계속 돈다(멈추려면 셀 중지 — 뒤에서 도는 생성은 계속)."""
    name = worker_name()
    jobs = DRIVE / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    (DRIVE / "status").mkdir(parents=True, exist_ok=True)
    log(f"일 기다림: {jobs / (name + '.json')}  (GPU {_gpu()})")
    t_end = time.time() + hours * 3600
    while time.time() < t_end:
        hb = dict(name=name, gpu=_gpu(), t=time.strftime("%m-%d %H:%M:%S"),
                  alive=[nm for nm, p in _W["procs"] if p.poll() is None])
        (DRIVE / "status" / f"{name}_serve.json").write_text(json.dumps(hb, ensure_ascii=False))
        jf = jobs / f"{name}.json"
        if jf.exists():
            job = json.loads(jf.read_text())
            jf.rename(jobs / f"{name}.{time.strftime('%H%M%S')}.taken")
            log(f"일 받음: {job}")
            try:
                if "bench" in job:
                    bench(job["bench"], int(job.get("seed", 900)), job.get("extra", ""))
                else:
                    gen(job["food"], job["seeds"], int(job.get("nproc", 2)), job.get("extra", ""), name=name)
            except Exception as e:  # noqa: BLE001
                log(f"일 실패: {e!r}")
        time.sleep(poll)


# ---------------------------------------------------------------- 학습

def install_lerobot(force=False):
    lock = DRIVE / "code" / "requirements_lerobot_lock.txt"
    if LPY.exists() and not force:
        r = sh([str(LPY), "-c", "import lerobot, torch; print(lerobot.__version__, torch.__version__, torch.cuda.is_available())"], check=False, quiet=True)
        if r.returncode == 0:
            log(f"lerobot 있음: {r.stdout.strip()}")
            return
    if shutil.which("ffmpeg") is None:
        sh("apt-get -qq update && apt-get -qq install -y ffmpeg > /dev/null")
    if shutil.which("uv") is None:
        sh(f"{sys.executable} -m pip install -q uv")
    t0 = time.time()
    shutil.rmtree(VENV, ignore_errors=True)
    sh(f"uv venv {VENV} --python 3.12 --seed -q", quiet=True)
    pins = [ln.split("+")[0] for ln in lock.read_text().split() if ln.startswith(("torch==", "torchvision=="))]
    rest = Path("/content/requirements_no_torch.txt")
    rest.write_text("\n".join(ln for ln in lock.read_text().splitlines() if not ln.startswith(("torch==", "torchvision=="))))
    sh(f"uv pip install --python {LPY} -q {' '.join(pins)} --index-url https://download.pytorch.org/whl/cu128")
    sh(f"uv pip install --python {LPY} -q -r {rest}")
    code = ("from huggingface_hub import snapshot_download as s; "
            "[print(r, s(r)) for r in ('lerobot/smolvla_base', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')]")
    sh([str(LPY), "-c", code], quiet=True)
    log(f"lerobot 설치·SmolVLA 바탕 모델 받기 {time.time() - t0:.0f}초")


def fetch_eps(foods):
    """Drive episodes/<재료>/*.tar → /content/food_eps/fetched/<재료>/ (이미 푼 판은 건너뜀)."""
    n = 0
    for food in foods:
        dst = EPS / "fetched" / food
        dst.mkdir(parents=True, exist_ok=True)
        for t in sorted((DRIVE / "episodes" / food).glob("ep*.tar")):
            if (dst / t.stem).exists():
                continue
            with tarfile.open(t) as tf:
                tf.extractall(dst, filter="data")
            n += 1
    log(f"판 받음: 새로 {n}")
    return [EPS / "fetched" / f for f in foods]


def qc_exclude(srcs):
    """qc_food.py 기준에 떨어진 단계 폴더 목록(변환에서 뺌)과 과제별 통과 수."""
    sys.path.insert(0, str(ROOTV / "scripts/cutting/food_warp"))
    import importlib
    import qc_food
    qc_food = importlib.reload(qc_food)   # [12-10 17:00] update_code() 로 바뀐 기준을 읽음 — 안 하면 커널이 처음 부른 옛 기준을 씀(food_sim_v1 채썰기 6/20, 새 기준 15/20)
    bad, by = [], {}
    for r in srcs:
        for m in sorted(Path(r).rglob("meta.json")):
            if m.parent.name not in ("slice", "julienne"):
                continue
            try:
                x = qc_food.check_stage(m.parent)
            except Exception as e:  # noqa: BLE001
                x = dict(ok=False, why=f"읽기 실패 {e!r}", task=m.parent.name)
            k = x.get("task") or m.parent.name
            by.setdefault(k, [0, 0])
            by[k][0] += int(bool(x["ok"]))
            by[k][1] += 1
            if not x["ok"]:
                bad.append(str(m.parent))
    return bad, {k: f"{v[0]}/{v[1]}" for k, v in by.items()}


def convert(name, foods, tasks=None, exclude=(), qc=True):
    srcs = fetch_eps(foods)
    root = DATA / name
    cmd = [str(LPY), str(ROOTV / "scripts/cutting/food_warp/to_lerobot_food.py"), "--src", *map(str, srcs), "--root", str(root), "--repo_id", f"local/{name}"]
    if tasks:
        cmd += ["--tasks", *tasks]
    exclude = list(exclude)
    if qc:
        bad, by = qc_exclude(srcs)
        exclude += bad
        log(f"거르기 통과(과제별): {by}, 뺌 {len(bad)}")
    if exclude:
        cmd += ["--exclude", *exclude]
    t0 = time.time()
    r = sh(cmd, check=False, quiet=True)
    log(f"변환 {name}: {(r.stdout.strip().splitlines() or ['실패: ' + r.stderr[-1500:]])[-1]} ({time.time() - t0:.0f}초)")
    if r.returncode == 0:
        (DRIVE / "lerobot").mkdir(parents=True, exist_ok=True)
        with tarfile.open(DRIVE / "lerobot" / f"{name}.tar", "w") as t:
            t.add(root, arcname=name)
    return r.returncode == 0


def _sync_ckpts(run, out):
    dst = DRIVE / "runs" / run
    dst.mkdir(parents=True, exist_ok=True)
    while True:
        ck = out / "checkpoints"
        if ck.exists():
            for s in sorted(p for p in ck.iterdir() if p.is_dir() and p.name != "last"):
                d = dst / "checkpoints" / s.name
                pm = s / "pretrained_model"
                if pm.exists() and not (d / "SYNCED.json").exists():
                    time.sleep(20)                      # 저장이 끝나기를 잠깐 기다림
                    shutil.copytree(pm, d / "pretrained_model", dirs_exist_ok=True)
                    (d / "SYNCED.json").write_text(json.dumps({"t": time.strftime("%F %T")}))
                    log(f"체크포인트 {run}/{s.name} → Drive")
        for f in ("train.log",):
            if (out.parent / f"{run}.log").exists():
                shutil.copy2(out.parent / f"{run}.log", dst / f)
        p = _W["train"]
        if p is not None and p.poll() is not None:
            (dst / "DONE.json").write_text(json.dumps({"rc": p.returncode, "t": time.strftime("%F %T")}))
            log(f"학습 {run} 끝 rc {p.returncode}")
            return
        time.sleep(120)


def train(name, steps=20000, batch=32, save_every=5000, seed=1000, num_workers=8, run=None, extra=()):
    """local/<name> 데이터셋으로 SmolVLA(lerobot/smolvla_base 이어 학습)를 뒤에서 학습. 체크포인트는 Drive runs/<run>/ 로."""
    run = run or f"{name}_smolvla_s{seed}"
    out = RUNS / run
    if out.exists():
        shutil.rmtree(out)
    RUNS.mkdir(parents=True, exist_ok=True)
    args = [str(VENV / "bin" / "lerobot-train"), "--policy.path=lerobot/smolvla_base", f"--rename_map={RENAME}",
            f"--dataset.repo_id=local/{name}", f"--dataset.root={DATA / name}", f"--batch_size={batch}", f"--steps={steps}",
            f"--save_freq={save_every}", "--log_freq=100", f"--seed={seed}", f"--output_dir={out}", f"--num_workers={num_workers}",
            "--policy.device=cuda", "--policy.push_to_hub=false", *extra]
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    fh = open(RUNS / f"{run}.log", "w")
    p = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    _W["train"] = p
    th = threading.Thread(target=_sync_ckpts, args=(run, out), daemon=True)
    th.start()
    _W["sync"] = th
    log(f"학습 시작 {run}: {steps} 스텝, 배치 {batch}, pid {p.pid}")
    return run


def train_status(run, n=8):
    f = RUNS / f"{run}.log"
    if f.exists():
        txt = f.read_text(errors="ignore").replace("\r", "\n")
        lines = [ln for ln in txt.splitlines() if "step:" in ln or "Error" in ln or "error" in ln or "Training:" in ln]
        print("\n".join(lines[-n:]))


# ---------------------------------------------------------------- 닫힌 고리 시험

def server(ckpt, port=6100, wait_s=300):
    """정책 서버(lerobot 파이썬)를 뒤에서 띄우고 준비될 때까지 기다림. ckpt = …/checkpoints/<스텝>/pretrained_model"""
    stop_server(port)
    logf = Path(f"/content/policy_{port}.log")
    fh = open(logf, "w")
    p = subprocess.Popen([str(LPY), str(ROOTV / "scripts/cutting/food_warp/policy_server_tofu.py"), "--ckpt", str(ckpt), "--port", str(port)],
                         stdout=fh, stderr=subprocess.STDOUT, start_new_session=True,
                         env=dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1"))
    _W.setdefault("servers", {})[port] = p
    t0 = time.time()
    while time.time() - t0 < wait_s:
        if "기다림" in logf.read_text(errors="ignore"):
            log(f"정책 서버 준비(포트 {port}, {time.time() - t0:.0f}초): {ckpt}")
            return p
        if p.poll() is not None:
            raise RuntimeError("정책 서버 죽음: " + logf.read_text(errors="ignore")[-2000:])
        time.sleep(3)
    raise RuntimeError("정책 서버 준비 시간 넘음")


def stop_server(port=6100):
    p = _W.get("servers", {}).get(port)
    if p is not None and p.poll() is None:
        os.killpg(p.pid, 15)


def ep_dir(food, seed, src="episodes"):
    """판 폴더를 VM 에 준비해 돌려줌. src="episodes": Drive 생성 판 tar 를 풂, "test": Drive test_scenes/<재료>/ep<seed>(시험 장면) 복사."""
    if src == "test":   # 작으니 매번 새로 복사(12-10 08:25: 감자 시험 장면을 Drive 에서 바꿨는데 VM 사본이 남아 옛 장면을 쓸 뻔함)
        d = Path("/content/food_test") / food / f"ep{seed:04d}"
        shutil.rmtree(d, ignore_errors=True)
        shutil.copytree(DRIVE / "test_scenes" / food / f"ep{seed:04d}", d)
        return d
    d = EPS / "fetched" / food / f"ep{seed:04d}"
    if not d.exists():
        (EPS / "fetched" / food).mkdir(parents=True, exist_ok=True)
        with tarfile.open(DRIVE / "episodes" / food / f"ep{seed:04d}.tar") as tf:
            tf.extractall(EPS / "fetched" / food, filter="data")
    return d


def closed_loop(food, seed, stage, name, policy="server", port=6100, max_s=0.0, extra_s=15.0, src="episodes"):
    """판 하나 닫힌 고리 시험 → Drive eval/<name>/<재료>_ep<seed>_<단계>/(result.json·video.mp4·traj.npz)."""
    d = ep_dir(food, seed, src)
    out = Path("/content/food_eval") / name / f"{food}_ep{seed:04d}_{stage}"
    cmd = [str(SPY), str(ROOTV / "scripts/cutting/food_warp/closed_loop_food.py"), "--ep_dir", str(d), "--stage", stage, "--policy", policy,
           "--port", str(port), "--out", str(out), "--extra_s", str(extra_s), "--max_s", str(max_s)]
    t0 = time.time()
    r = sh(cmd, check=False, quiet=True, env=sim_env(), cwd=str(ROOTV))
    tail = [ln for ln in r.stdout.splitlines() if ln.startswith("{") or "!!" in ln][-1:] or [r.stderr[-800:]]
    dst = DRIVE / "eval" / name / out.name
    if out.exists():
        shutil.copytree(out, dst, dirs_exist_ok=True)
    log(f"닫힌 고리 {food} {seed} {stage} {policy}: rc {r.returncode}, {time.time() - t0:.0f}초 | {tail[0][:400]}")
    return r.returncode


def evaluate(ckpt, name, tests, port=6100):
    """tests: [(재료, seed, 단계), …] 시험 장면(Drive test_scenes)으로 차례로 닫힌 고리 → Drive eval/<name>/summary.json."""
    server(ckpt, port)
    rows = []
    try:
        for food, seed, stage in tests:
            closed_loop(food, seed, stage, name, port=port, src="test")
            f = Path("/content/food_eval") / name / f"{food}_ep{seed:04d}_{stage}" / "result.json"
            if f.exists():
                r = json.loads(f.read_text())
                rows.append({k: r.get(k) for k in ("ep", "stage", "task", "sec", "stop", "cuts_through", "plan_cuts", "piece_width_mm", "success")}
                            | {"food": food})
            (DRIVE / "eval" / name).mkdir(parents=True, exist_ok=True)
            (DRIVE / "eval" / name / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    finally:
        stop_server(port)
    ok = {}
    for r in rows:
        k = f"{r['food']}_{r['stage']}"
        ok.setdefault(k, [0, 0])
        ok[k][0] += int(bool(r["success"]))
        ok[k][1] += 1
    log(f"시험 {name} 끝: {ok}")
    return rows


def chain(name, foods=("potato", "pork"), steps=8000, batch=32, save_every=2000, seed=1000, tests=(), exclude=(), num_workers=8, resume=()):
    """뒤 스레드에서: 변환 → 학습 → (끝나면) 마지막 체크포인트로 시험 장면 닫힌 고리. 셀은 바로 끝난다. 진행은 Drive logs/notebook.log.
    resume: 다 끝난 뒤(실패해도) 다시 시작할 생성 [(재료, seeds, nproc, extra), …] — GPU 가 놀지 않게."""
    def work():
        try:
            _work()
        finally:
            for food, seeds, nproc, extra in resume:
                try:
                    gen(food, seeds, nproc=nproc, extra=extra)
                except Exception as e:  # noqa: BLE001
                    log(f"생성 다시 시작 실패 {food}: {e!r}")

    def _work():
        try:
            if not convert(name, list(foods), exclude=exclude):
                return
            run = train(name, steps=steps, batch=batch, save_every=save_every, seed=seed, num_workers=num_workers)
            while _W["train"].poll() is None:
                time.sleep(60)
            ck = RUNS / run / "checkpoints" / "last" / "pretrained_model"
            if _W["train"].returncode != 0 or not ck.exists():
                log(f"학습 실패 rc {_W['train'].returncode}")
                return
            if tests:
                evaluate(str(ck), f"{run}_last", list(tests))
            (DRIVE / "runs" / run / "CHAIN_DONE.json").write_text(json.dumps({"t": time.strftime("%F %T")}))
        except Exception as e:  # noqa: BLE001
            log(f"chain 실패: {e!r}")
    th = threading.Thread(target=work, daemon=True)
    th.start()
    _W["chain"] = th
    log(f"chain 시작 {name}: 재료 {foods}, {steps} 스텝, 시험 {len(tests)}판")
    return th


def finish(unassign=True):
    stop_gen()
    if unassign:
        from google.colab import runtime
        log("런타임 반납")
        runtime.unassign()
