"""[12-09] Colab 에서 두부 v2 SmolVLA 를 시험하는 도우미 — 오프라인 시험과 시뮬 닫힌 고리(학습 도우미 tofu_colab.py 와 따로:
학습 곁 스레드가 도는 중에 tofu_colab 을 다시 불러오면 손잡이를 잃어서, 시험 함수는 이 파일에 둔다).
노트북 셀에서:  import tofu_eval_colab as E
  E.install_sim_env()                  # /content/simvenv(파이썬 3.11, torch 2.7 cu128, taichi·gsplat·mujoco) + gsplat CUDA 컴파일(처음 몇 분)
  E.restore_sim()                      # Drive sim/tofu_sim.tar → /content/tofu_sim(저장소 꼴: scripts/·third_party/·reports/89·data/tofu_gs)
  E.offline(ckpt, name)                # 떼어 둔 16판 오프라인 시험 → Drive eval/offline/<name>.npz
  E.closed_loop(ckpt, eps, task, name) # 정책 서버를 띄우고 판마다 시뮬 → Drive eval/closed_loop/<name>/<판>_<지시>/
  E.ckpts(run)                         # Drive 에 올라온 체크포인트 목록
"""
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

DRIVE = Path(os.environ.get("TOFU_DRIVE", "/content/drive/MyDrive/colab_tofu"))
CODE = Path(os.environ.get("TOFU_CODE", "/content/tofu_code"))
LPY = Path(os.environ.get("TOFU_VENV", "/content/venv")) / "bin" / "python"      # lerobot
SIMV = Path("/content/simvenv")
SPY = SIMV / "bin" / "python"
SIM = Path("/content/tofu_sim")
DATA = Path(os.environ.get("TOFU_DATA", "/content/tofu_data"))
LOCAL = Path("/content/tofu_eval")


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    try:   # 로컬에서 rclone cat 으로 보려고 Drive 에도(열고-쓰고-닫기마다 올라감)
        (DRIVE / "eval").mkdir(parents=True, exist_ok=True)
        with open(DRIVE / "eval" / "status.log", "a") as fh:
            fh.write(line + "\n")
    except Exception:  # noqa: BLE001
        pass


def sh(cmd, check=True, env=None, quiet=False, cwd=None):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, env=env, cwd=cwd)
    if not quiet and r.stdout.strip():
        print(r.stdout[-3000:], flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"실패({r.returncode}): {cmd}\n{r.stderr[-3000:]}")
    return r


def sim_env():
    """시뮬 파이썬 환경 변수: gsplat 컴파일(nvcc)·L4(sm_89)"""
    env = dict(os.environ)
    cuda = "/usr/local/cuda"
    env.update(CUDA_HOME=cuda, PATH=f"{SIMV}/bin:{cuda}/bin:" + env.get("PATH", ""), TORCH_CUDA_ARCH_LIST=env.get("TORCH_CUDA_ARCH_LIST", "8.9"),
               MAX_JOBS="8", PYTHONUNBUFFERED="1")
    return env


def install_sim_env(force=False):
    """시뮬 환경: 파이썬 3.11, torch 2.7.0+cu128, numpy 1.26.4, taichi 1.7.4, gsplat 1.5.3, mujoco 4.1.0"""
    t0 = time.time()
    if SPY.exists() and not force:
        r = sh([str(SPY), "-c", "import torch, taichi, gsplat, mujoco; print(torch.__version__, taichi.__version__, gsplat.__version__, mujoco.__version__)"],
               check=False, quiet=True)
        if r.returncode == 0:
            log(f"시뮬 환경 있음: {r.stdout.strip().splitlines()[-1]}")
            return
    if shutil.which("uv") is None:
        sh(f"{sys.executable} -m pip install -q uv")
    shutil.rmtree(SIMV, ignore_errors=True)
    sh(f"uv venv {SIMV} --python 3.11 --seed -q", quiet=True)
    sh(f"uv pip install --python {SPY} -q torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128")
    sh(f"uv pip install --python {SPY} -q numpy==1.26.4 taichi==1.7.4 gsplat==1.5.3 mujoco==4.1.0 opencv-python-headless==4.11.0.86 "
       f"scipy pillow jaxtyping rich ninja imageio plyfile trimesh")
    nv = sh("ls -d /usr/local/cuda*/ 2>/dev/null; /usr/local/cuda/bin/nvcc --version | tail -2", check=False, quiet=True).stdout.strip()
    log(f"설치 {time.time() - t0:.0f}초 | CUDA: {nv}")
    # gsplat 은 처음 쓸 때 CUDA 코드를 컴파일한다 → 여기서 한 번(작은 그림)
    code = ("import torch, time; t=time.time(); from gsplat import rasterization; d='cuda';"
            "m=torch.rand(100,3,device=d)+torch.tensor([0,0,2.0],device=d); q=torch.zeros(100,4,device=d); q[:,0]=1;"
            "img,al,_=rasterization(m,q,torch.full((100,3),0.01,device=d),torch.ones(100,device=d),torch.rand(100,3,device=d),"
            "torch.eye(4,device=d)[None],torch.tensor([[[100.,0,32],[0,100.,32],[0,0,1]]],device=d),64,64);"
            "print('gsplat OK', tuple(img.shape), round(time.time()-t), 's')")
    r = sh([str(SPY), "-c", code], env=sim_env(), check=False, quiet=True)
    log((r.stdout.strip().splitlines() or ["gsplat 실패: " + r.stderr[-2000:]])[-1])
    r = sh([str(SPY), "-c", "import taichi as ti; ti.init(arch=ti.cuda); print('taichi cuda OK')"], env=sim_env(), check=False, quiet=True)
    log((r.stdout.strip().splitlines() or ["taichi 실패: " + r.stderr[-1500:]])[-1])


def restore_sim(force=False):
    tar = DRIVE / "sim" / "tofu_sim.tar"
    if force:
        shutil.rmtree(SIM, ignore_errors=True)
    SIM.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar) as t:
        t.extractall(SIM, filter="data")
    man = json.loads((SIM / "sim_manifest.json").read_text())
    log(f"시뮬 묶음 풂: {man.get('uploaded_at')} · 판 {len(man.get('episodes', []))}")
    return man


def ckpts(run="v2_smolvla_s1000", quiet=False):
    d = DRIVE / "runs" / run / "checkpoints"
    out = sorted(p.name for p in d.iterdir() if (p / "SYNCED.json").exists()) if d.exists() else []   # 복사가 끝난 것만
    if not quiet:
        print(run, out)
    return [str(d / s / "pretrained_model") for s in out]


def local_ckpt(ckpt):
    """Drive 체크포인트를 VM 로컬로 복사(Drive 에서 바로 읽으면 느리고 끊길 수 있음)"""
    src = Path(ckpt)
    dst = LOCAL / "ckpt" / src.parent.parent.parent.name / src.parent.name
    if not (dst / "model.safetensors").exists():
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.iterdir():
            shutil.copy2(f, dst / f.name)
    return str(dst)


def offline(ckpt, name, stride=3, batch=16):
    out = DRIVE / "eval" / "offline" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ck = local_ckpt(ckpt)
    cmd = [str(LPY), str(SIM / "scripts/cutting/tofu_warp/vla/offline_eval_tofu.py"), "--ckpt", ck, "--root", str(DATA / "tofu_gs_v2"),
           "--split", str(CODE / "split_v2.json"), "--stride", str(stride), "--batch", str(batch), "--out", str(out)]
    r = sh(cmd, check=False, quiet=True, env=dict(os.environ, TOKENIZERS_PARALLELISM="false"))
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("{") or "저장" in ln]
    print("\n".join(lines[-3:]) or r.stderr[-3000:], flush=True)
    log(f"오프라인 {name}: {time.time() - t0:.0f}초 → {out}")
    return out


_SERVER = {}


def server(ckpt, port=6100, n_action_steps=10):
    """정책 서버를 뒤에서 띄움(같은 체크포인트·설정이면 그대로 씀)"""
    key = (ckpt, port, n_action_steps)
    p = _SERVER.get("proc")
    if p is not None and p.poll() is None and _SERVER.get("key") == key:
        return p
    stop_server()
    ck = local_ckpt(ckpt)
    LOCAL.mkdir(parents=True, exist_ok=True)
    lg = open(LOCAL / f"server_{port}.log", "w")
    p = subprocess.Popen([str(LPY), str(SIM / "scripts/cutting/tofu_warp/vla/policy_server_tofu.py"), "--ckpt", ck, "--port", str(port),
                          "--n_action_steps", str(n_action_steps)], stdout=lg, stderr=subprocess.STDOUT,
                         env=dict(os.environ, TOKENIZERS_PARALLELISM="false"))
    for _ in range(180):
        time.sleep(1)
        if "기다림" in (LOCAL / f"server_{port}.log").read_text(errors="ignore"):
            break
        if p.poll() is not None:
            raise RuntimeError((LOCAL / f"server_{port}.log").read_text()[-3000:])
    _SERVER.update(proc=p, key=key)
    log(f"정책 서버 pid {p.pid} · {ck} · 실행 {n_action_steps} 틱")
    return p


def stop_server():
    p = _SERVER.get("proc")
    if p is not None and p.poll() is None:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
    _SERVER.clear()


def run_episode(ep, task, outdir, policy="server", port=6100, extra=()):
    outdir.mkdir(parents=True, exist_ok=True)
    cmd = [str(SPY), str(SIM / "scripts/cutting/tofu_warp/vla/closed_loop_tofu.py"), "--ep", ep, "--task", task, "--policy", policy,
           "--port", str(port), "--out", str(outdir), *extra]
    with open(outdir / "run.log", "w") as lg:
        r = subprocess.run(cmd, stdout=lg, stderr=subprocess.STDOUT, env=sim_env(), cwd=str(SIM))
    res = outdir / "result.json"
    if r.returncode != 0 or not res.exists():
        tail = (outdir / "run.log").read_text(errors="ignore")[-2500:]
        log(f"⚠️ {ep} {task}: 실패(코드 {r.returncode})\n{tail}")
        return None
    return json.loads(res.read_text())


def closed_loop(ckpt, eps, task="own", name="cl", policy="server", port=6100, n_action_steps=10, extra=(), to_drive=True):
    """판마다 시뮬 한 번(판 하나 = 파이썬 프로세스 하나: taichi 장 정리·실패 격리). 결과는 VM 에 쓰고 판마다 Drive 로 복사."""
    if policy == "server":
        server(ckpt, port, n_action_steps)
    root = LOCAL / "closed_loop" / name
    rows = []
    for ep in eps:
        t0 = time.time()
        od = root / f"{ep}_{task}"
        r = run_episode(ep, task, od, policy=policy, port=port, extra=extra)
        if r is not None:
            rows.append(r)
            log(f"{ep} {r['scene_kind']}→지시 {r['told']}: 성공 {r['success']} · 끝까지 썬 선 {r['cut_through_lines']} · "
                f"편 {r['piece_cm']} cm · 붙음 {r['stuck_frac_by_band']} · {r['sec']}초({r['stop']}) · 걸린 {time.time() - t0:.0f}초")
        if to_drive:
            dd = DRIVE / "eval" / "closed_loop" / name / od.name
            shutil.copytree(od, dd, dirs_exist_ok=True)
    (root / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    if to_drive:
        shutil.copy2(root / "summary.json", DRIVE / "eval" / "closed_loop" / name / f"summary_{task}.json")
    ok = sum(bool(r["success"]) for r in rows)
    log(f"닫힌 고리 {name}/{task}: 성공 {ok}/{len(rows)} (판 {len(eps)})")
    return rows


# ------------------------------------------------------------------ 따로 프로세스로(셀·커널을 붙잡지 않음)
_JOBS = {}


def launch(name, fn, **kw):
    """E.<fn>(**kw) 를 따로 파이썬 프로세스로 돌린다. 출력 /content/tofu_eval/job_<name>.log → tail(name) 으로 본다.
    커널(셀)이 비어 있어 다른 셀(학습 지켜보기 등)을 그대로 쓸 수 있다."""
    LOCAL.mkdir(parents=True, exist_ok=True)
    lg = LOCAL / f"job_{name}.log"
    code = (f"import sys, json; sys.path.insert(0, {str(CODE)!r}); import tofu_eval_colab as E; "
            f"E.{fn}(**json.loads({json.dumps(json.dumps(kw))}))")
    p = subprocess.Popen([sys.executable, "-u", "-c", code], stdout=open(lg, "w"), stderr=subprocess.STDOUT, env=dict(os.environ),
                         start_new_session=True)
    _JOBS[name] = p
    (LOCAL / f"job_{name}.pid").write_text(str(p.pid))
    log(f"띄움 {name}: pid {p.pid}, 기록 {lg}")
    return p


def tail(name, n=20):
    lg = LOCAL / f"job_{name}.log"
    p = _JOBS.get(name)
    st = "도는 중" if (p is not None and p.poll() is None) else (f"끝(코드 {p.poll()})" if p is not None else "모름(이 커널이 띄운 것 아님)")
    print(f"[{name}] {st}")
    if lg.exists():
        print("\n".join(lg.read_text(errors="ignore").splitlines()[-n:]), flush=True)


def night(run="v2_smolvla_s1000", offline_steps=(5000, 10000, 15000, 20000), own_eps=None, swap_eps=None, own_freeze_cm=4.0,
          auto_unassign_after_min=30.0, wait_hours=7.0):
    """밤새 차례(launch 로 띄움):
    ① 체크포인트가 Drive 에 올라올 때마다 오프라인 시험(학습과 GPU 를 나눠 쓰지만 몇 분)
    ② 학습 끝(Drive DONE.json) 뒤 마지막 체크포인트로 시뮬 닫힌 고리 — 원래 지시문(own_eps, 기본 16판, 데이터처럼 먼 두부 얼림) →
       지시문 바꿔(swap_eps, 기본 8판, 얼림 끔: 다른 자리를 썰 수 있어서)
    ③ 끝나면 auto_unassign_after_min 분 기다렸다가(그사이 /content/tofu_eval/KEEP 파일이 있거나 Claude 가 먼저 반납하면 안 함)
       런타임 반납 — Claude 세션이 끊겨도 CU 가 계속 나가지 않게 하는 안전망."""
    man = json.loads((SIM / "sim_manifest.json").read_text())
    eps = man["episodes"]
    own_eps = own_eps or eps
    swap_eps = swap_eps or (eps[:4] + eps[8:12])
    done = set()
    drun = DRIVE / "runs" / run
    t_start = time.time()
    log(f"밤 차례 시작: 오프라인 {offline_steps}, 닫힌 고리 own {len(own_eps)} · swap {len(swap_eps)}")
    while True:
        avail = {int(Path(c).parent.name): c for c in ckpts(run, quiet=True)}
        for st in offline_steps:
            if st in avail and st not in done and (DRIVE / "eval" / "offline" / f"{run}_{st:06d}.npz").exists():
                done.add(st)                                   # 런타임이 끊겨 다시 띄운 경우: 이미 한 시험은 건너뜀
                log(f"오프라인 {st}: Drive 에 이미 있음 — 건너뜀")
            if st in avail and st not in done:
                try:
                    offline(avail[st], f"{run}_{st:06d}")
                except Exception as e:  # noqa: BLE001
                    log(f"⚠️ 오프라인 {st} 실패: {e}")
                done.add(st)
        if (drun / "DONE.json").exists():
            left = [s for s in offline_steps if s in avail and s not in done]
            if not left:
                break
        if time.time() - t_start > wait_hours * 3600:      # 학습이 실패해 DONE.json 이 안 생기는 경우
            log(f"⚠️ {wait_hours} 시간 넘게 DONE.json 없음 → 있는 마지막 체크포인트로 넘어감")
            break
        time.sleep(120)
    if not ckpts(run, quiet=True):
        log("체크포인트 없음 → 끝")
        return
    last = ckpts(run, quiet=True)[-1]
    log(f"학습 끝 → 닫힌 고리: {last}")
    try:
        closed_loop(last, own_eps, "own", name=f"{run}_last", extra=("--freeze_gap_cm", str(own_freeze_cm)) if own_freeze_cm else ())
        closed_loop(last, swap_eps, "swap", name=f"{run}_last")
    finally:
        stop_server()
    (DRIVE / "eval" / "NIGHT_DONE.json").write_text(json.dumps({"t": time.strftime("%F %T"), "last": last}, ensure_ascii=False))
    log("밤 차례 끝 — 결과는 Drive eval/")
    if auto_unassign_after_min and auto_unassign_after_min > 0:
        time.sleep(auto_unassign_after_min * 60)
        if (LOCAL / "KEEP").exists():
            log("KEEP 파일 있음 → 반납 안 함")
            return
        log("안전망: 런타임 반납")
        try:
            from google.colab import runtime
            runtime.unassign()
        except Exception as e:  # noqa: BLE001
            log(f"반납 실패: {e}")
