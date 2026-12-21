"""[12-09] Colab 에서 두부 합성 데이터(v2, reports/89) 로 SmolVLA 를 학습하는 도우미 — 칼 접착 실험 도우미(scripts/vla/colab/adh_colab.py)를 고친 것.
노트북 tofu_colab.ipynb 의 셀이 부른다. 먼저 로컬에서 `bash scripts/cutting/tofu_warp/vla/upload_tofu.sh` 로 데이터·코드·노트북을 Drive 에 올린다.
  Drive: colab_tofu/{data/tofu_gs_v2.tar, code/(이 파일·잠금 파일·split_v2.json·manifest.json), runs/<실행 이름>/(체크포인트·로그·DONE.json)}
  VM 로컬: /content/venv(로컬 conda lerobot 과 같은 판), /content/tofu_data(데이터), /content/tofu_runs/<실행 이름>(학습 출력)
학습/시험 나누기: 160판을 모두 넘기되(--dataset.episodes) 시험 16판을 과제마다 맨 뒤에 두고 --dataset.eval_split 0.1 →
과제마다 맨 뒤 8판이 검증 손실(--eval_steps 마다)과 학습 뒤 시험에 쓰인다(scripts/cutting/tofu_warp/vla/make_split.py).
실행 이름 = <판>_<정책>_s<학습 seed>(예: v2_smolvla_s1000).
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

DRIVE = Path(os.environ.get("TOFU_DRIVE", "/content/drive/MyDrive/colab_tofu"))
CODE = Path(os.environ.get("TOFU_CODE", "/content/tofu_code"))
VENV = Path(os.environ.get("TOFU_VENV", "/content/venv"))
DATA = Path(os.environ.get("TOFU_DATA", "/content/tofu_data"))
RUNS = Path(os.environ.get("TOFU_RUNS", "/content/tofu_runs"))
PY = VENV / "bin" / "python"
RENAME = '{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}'
REPO = {"v2": "local/elrobot_tofu_gs_v2"}
DEFAULT = dict(policy="smolvla", steps=20_000, batch=32, save_every=5_000, num_workers=8, lr=None, image_aug=False, eval_steps=2_000, log_freq=200)
_STATE = {"thread": None, "proc": None, "current": None, "log": None, "stop": False, "history": []}


def _now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sh(cmd, check=True, env=None, quiet=False):
    r = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, env=env)
    if not quiet and r.stdout.strip():
        print(r.stdout.strip()[-3000:], flush=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"명령 실패({r.returncode}): {cmd}\n{r.stderr[-3000:]}")
    return r


def run_name(arm, policy, seed):
    return f"{arm}_{policy}_s{int(seed)}"


# ---------------------------------------------------------------- 1. 런타임·설치·데이터

def check_runtime():
    r = sh("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", check=False, quiet=True)
    disk = shutil.disk_usage("/content" if Path("/content").exists() else "/")
    info = {"gpu": r.stdout.strip() or "없음", "cpus": os.cpu_count(), "disk_free_gb": round(disk.free / 1e9, 1), "drive": str(DRIVE),
            "drive_ok": DRIVE.exists()}
    man = DRIVE / "code" / "manifest.json"
    if man.exists():
        info["upload"] = json.loads(man.read_text())
    print(json.dumps(info, ensure_ascii=False, indent=1), flush=True)
    if "T4" in info["gpu"]:
        log("⚠️ T4: bf16 계산 장치가 없어 SmolVLA(시각·언어 모델 bf16)가 느리거나 일부 연산이 안 될 수 있음 — L4·G4·A100 권장(11-30 계획 10절)")
    elif not any(g in info["gpu"] for g in ("A100", "H100", "L4", "RTX PRO", "Blackwell", "B200")):
        log(f"⚠️ 처음 보는 GPU({info['gpu']}) — 시험 학습(smoke)으로 속도부터 잴 것")
    return info


def install_env(force=False):
    """/content/venv 에 로컬 conda lerobot 환경과 같은 판(잠금 파일)을 깐다(약 3~6분, pi05_colab.install_env 와 같은 순서)."""
    lock = CODE / "requirements_lerobot_lock.txt"
    if PY.exists() and not force:
        r = sh([str(PY), "-c", "import lerobot, torch; print(lerobot.__version__, torch.__version__, torch.cuda.is_available())"], check=False, quiet=True)
        if r.returncode == 0:
            log(f"이미 설치됨: lerobot·torch·CUDA {r.stdout.strip()}")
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
    sh(f"uv pip install --python {PY} -q {' '.join(pins)} --index-url https://download.pytorch.org/whl/cu128")
    sh(f"uv pip install --python {PY} -q -r {rest}")
    r = sh([str(PY), "-c", "import torch, lerobot; print('torch', torch.__version__, '| lerobot', lerobot.__version__, '| CUDA', torch.cuda.is_available(), "
            "torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-')"], quiet=True)
    log(f"설치 {time.time() - t0:.0f}초: {r.stdout.strip()}")


def restore_data(arms=("v2",)):
    """Drive data/tofu_gs_<판>.tar → /content/tofu_data/tofu_gs_<판>, 그리고 한 프레임 실제로 읽어 봄(영상 풀기 확인)."""
    DATA.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        dst = DATA / f"tofu_gs_{arm}"
        if not (dst / "meta" / "info.json").exists():
            tar = DRIVE / "data" / f"tofu_gs_{arm}.tar"
            if not tar.exists():
                raise SystemExit(f"{tar} 없음 → 로컬에서 upload_tofu.sh 를 다시")
            t0 = time.time()
            with tarfile.open(tar) as t:
                t.extractall(DATA, filter="data")
            log(f"tofu_gs_{arm}: 풂 ({time.time() - t0:.0f}초)")
        info = json.loads((dst / "meta" / "info.json").read_text())
        code = ("import sys; from lerobot.datasets.lerobot_dataset import LeRobotDataset; ds = LeRobotDataset(sys.argv[1], root=sys.argv[2]); "
                "x = ds[len(ds) // 2]; print({k: tuple(v.shape) for k, v in x.items() if hasattr(v, 'shape')}, '|', x['task'])")
        r = sh([str(PY), "-c", code, REPO[arm], str(dst)], check=False, quiet=True)
        print(f"  tofu_gs_{arm}: 에피소드 {info['total_episodes']}, 프레임 {info['total_frames']} | "
              f"{(r.stdout.strip().splitlines() or ['읽기 실패: ' + r.stderr[-300:]])[-1]}", flush=True)


def prefetch_models():
    """SmolVLA 바탕 모델·그 안의 VLM 을 미리 받음(공개 모델 — 토큰 필요 없음)."""
    code = ("from huggingface_hub import snapshot_download as s; "
            "[print(r, s(r)) for r in ('lerobot/smolvla_base', 'HuggingFaceTB/SmolVLM2-500M-Video-Instruct')]")
    sh([str(PY), "-c", code], quiet=False)


# ---------------------------------------------------------------- 2. 학습 하나

def _entry(c):
    """학습 실행기. 11-30 본 실험: c['encoding'] == 'v3' 이면 train_rel.py(행동 = 묶음 시작 손 자리 기준 상대 이동,
    로컬 train_local.sh ENCODING=v3 와 같음 — 코드 폴더에 train_rel.py·rel_dataset.py·encoding.py 가 함께 있어야 함)."""
    if c.get("encoding") == "v3":
        return [str(PY), str(CODE / "train_rel.py")]
    return [str(VENV / "bin" / "lerobot-train")]


def train_args(arm, policy, seed, c, out, steps=None):
    """lerobot-train 인자(로컬 scripts/vla/adh/train_local.sh 와 같은 내용).
    11-30: 판마다 스텝·저장 간격이 다를 수 있음(c['steps_by_arm']·c['save_by_arm'] — 본 실험은 에폭을 같게 해 판마다 스텝이 다름)."""
    a = _entry(c)
    if policy == "smolvla":
        a += ["--policy.path=lerobot/smolvla_base", f"--rename_map={RENAME}"]
    elif policy == "act":
        a += ["--policy.type=act", "--policy.chunk_size=20", "--policy.n_action_steps=10"]
    else:
        raise ValueError(f"정책 {policy}: smolvla 또는 act")
    st = steps or (c.get("steps_by_arm") or {}).get(arm) or c["steps"]
    sv = (c.get("save_by_arm") or {}).get(arm) or c.get("save_every") or st   # 속도 시험(계획 없음)은 끝에만 저장
    split = json.loads((CODE / f"split_{arm}.json").read_text())
    a += [f"--dataset.repo_id={REPO[arm]}", f"--dataset.root={DATA / f'tofu_gs_{arm}'}",
          f"--dataset.episodes={json.dumps(split['episodes_ordered'])}", f"--dataset.eval_split={split['eval_split']}",
          f"--eval_steps={c.get('eval_steps', 0) if steps is None else 0}", f"--batch_size={c['batch']}",
          f"--steps={st}", f"--save_freq={sv}", f"--log_freq={c.get('log_freq', 100)}", f"--seed={int(seed)}",
          f"--output_dir={out}", f"--num_workers={c['num_workers']}", f"--policy.device={c.get('device', 'cuda')}", "--policy.push_to_hub=false",
          "--wandb.enable=false"]
    if c.get("lr"):
        a += [f"--policy.optimizer_lr={c['lr']}"]
    if c.get("image_aug"):
        a += ["--dataset.image_transforms.enable=true"]
    return a


def _env():
    e = dict(os.environ)
    e.update(HF_HUB_DISABLE_PROGRESS_BARS="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    return e


def _done_steps(ck):
    last = Path(ck) / "last"
    if not last.exists():
        return []
    top = int(Path(os.path.realpath(last)).name)
    return sorted(int(p.name) for p in Path(ck).iterdir() if p.name.isdigit() and int(p.name) <= top)


def _copy_tree(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in Path(src).rglob("*"):
        if f.is_file():
            t = dst / f.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, t)
            n += f.stat().st_size
    return n


def _sync(name, out, final=False):
    """새로 저장된 체크포인트(pretrained_model)를 Drive runs/<name>/checkpoints/<스텝>/ 로, 가장 최근 이어 하기 상태를 resume/ 로."""
    drun = DRIVE / "runs" / name
    ck = Path(out) / "checkpoints"
    steps = _done_steps(ck)
    for s in steps:
        d = drun / "checkpoints" / f"{s:06d}"
        if (d / "SYNCED.json").exists():
            continue
        t0 = time.time()
        n = _copy_tree(ck / f"{s:06d}" / "pretrained_model", d / "pretrained_model")
        (d / "SYNCED.json").write_text(json.dumps({"step": s, "bytes": n, "time": _now()}))
        log(f"Drive ← {name} {s:06d} 가중치 {n / 1e9:.2f} GB ({time.time() - t0:.0f}초)")
    if steps and not final:
        s = steps[-1]
        ts = ck / f"{s:06d}" / "training_state"
        rd = drun / "resume" / f"{s:06d}"
        if ts.exists() and not (rd / "RESUME.json").exists():
            _copy_tree(ts, rd / "training_state")
            (rd / "RESUME.json").write_text(json.dumps({"step": s, "time": _now()}))
            for old in (drun / "resume").iterdir():
                if old.name != rd.name:
                    shutil.rmtree(old, ignore_errors=True)
    for f in Path(out).glob("*.log"):
        shutil.copyfile(f, drun / f.name)


def _restore(name, out):
    """Drive 의 마지막 이어 하기 상태 → 로컬 체크포인트(같은 /content 경로라 train_config.json 그대로 씀). 돌려줌: 이어 할 스텝 또는 None."""
    drun = DRIVE / "runs" / name
    rs = sorted((drun / "resume").glob("*/RESUME.json")) if (drun / "resume").exists() else []
    if not rs:
        return None
    s = json.loads(rs[-1].read_text())["step"]
    loc = Path(out) / "checkpoints" / f"{s:06d}"
    if not (loc / "pretrained_model" / "train_config.json").exists():
        _copy_tree(drun / "checkpoints" / f"{s:06d}" / "pretrained_model", loc / "pretrained_model")
        _copy_tree(drun / "resume" / f"{s:06d}" / "training_state", loc / "training_state")
    last = Path(out) / "checkpoints" / "last"
    if last.is_symlink() or last.exists():
        last.unlink()
    last.symlink_to(f"{s:06d}")
    return s


def train_one(arm, policy, seed, c, steps=None, smoke=False):
    """학습 하나(막힘). smoke = 짧은 시험(Drive 에 안 남김)."""
    name = run_name(arm, policy, seed) + ("_smoke" if smoke else "")
    out = RUNS / name
    drun = DRIVE / "runs" / name
    if not smoke and (drun / "DONE.json").exists():
        log(f"{name}: 이미 끝남(Drive DONE.json) — 건너뜀")
        return json.loads((drun / "DONE.json").read_text())
    if not smoke and (drun / "LOCAL.json").exists():   # 11-30: 로컬(main_s2.sh)이 이 실행을 맡기로 함 → Colab 은 안 함
        log(f"{name}: 로컬이 맡음(Drive LOCAL.json) — 건너뜀")
        return {"name": name, "returncode": None, "hours": 0, "skipped": "local"}
    if not smoke:
        drun.mkdir(parents=True, exist_ok=True)
        gpu = sh("nvidia-smi --query-gpu=name --format=csv,noheader", check=False, quiet=True).stdout.strip()
        (drun / "STARTED.json").write_text(json.dumps({"start": _now(), "gpu": gpu}, ensure_ascii=False))   # 로컬 main_s2.sh 가 보고 기다림
    rs = None if smoke else _restore(name, out)
    if rs is not None:
        args = _entry(c) + [f"--config_path={out / 'checkpoints' / 'last' / 'pretrained_model' / 'train_config.json'}", "--resume=true"]
        log(f"{name}: Drive 의 {rs} 스텝에서 이어 함")
    else:
        if out.exists():
            shutil.rmtree(out)
        args = train_args(arm, policy, seed, c, out, steps=steps)
    logf = RUNS / f"{name}.log"
    RUNS.mkdir(parents=True, exist_ok=True)
    if not smoke:
        (drun / "config.json").write_text(json.dumps({"arm": arm, "policy": policy, "seed": seed, "cfg": c, "args": args, "start": _now()}, indent=1))
    t0 = time.time()
    with open(logf, "a") as fh:
        p = subprocess.Popen(args, stdout=fh, stderr=subprocess.STDOUT, env=_env())
        _STATE.update(proc=p, current=name, log=str(logf))
        while p.poll() is None:
            time.sleep(30)
            if not smoke:
                try:
                    _sync(name, out)
                except Exception as e:  # noqa: BLE001 - 복사 실패해도 학습은 계속
                    log(f"🔴 Drive 복사 실패(다음에 다시): {e}")
            if _STATE["stop"]:
                p.terminate()
    rc = p.returncode
    res = {"name": name, "returncode": rc, "hours": round((time.time() - t0) / 3600, 3), "end": _now(), "log_tail": _tail(logf, 3)}
    if not smoke:
        shutil.copyfile(logf, drun / logf.name)
        _sync(name, out, final=True)
        if rc == 0:
            (drun / "DONE.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    _STATE.update(proc=None, current=None)
    return res


def _tail(f, n):
    try:
        return [ln for ln in Path(f).read_text(errors="ignore").splitlines() if "step:" in ln][-n:]
    except OSError:
        return []


# ---------------------------------------------------------------- 3. 시험·차례·지켜보기

def smoke(c, arm="v2", policy="smolvla", steps=40, est_steps=None):
    """같은 설정으로 짧게 학습 → 스텝당 초·GPU 메모리 → 차례 전체 시간 어림.
    11-30: 진행 줄이 6 개쯤 찍히게 log_freq 를 줄이고(첫 줄은 데움이라 뺌), est_steps({판: 스텝})가 있으면 판마다 시간을 어림한다."""
    c = dict(c, log_freq=max(5, min(int(c.get("log_freq", 100)), steps // 6)))
    log(f"시험 학습 {arm} {steps} 스텝(진행 줄 {c['log_freq']} 스텝마다)")
    res = train_one(arm, policy, 0, c, steps=steps, smoke=True)
    rows = [ln for ln in Path(RUNS / f"{run_name(arm, policy, 0)}_smoke.log").read_text(errors="ignore").splitlines() if "updt_s:" in ln]
    upd = [float(ln.split("updt_s:")[1].split()[0]) for ln in rows]
    dat = [float(ln.split("data_s:")[1].split()[0]) for ln in rows if "data_s:" in ln]
    mem = sh("nvidia-smi --query-gpu=name,memory.used --format=csv,noheader", check=False, quiet=True).stdout.strip()
    u, dd = (upd[1:] or upd), (dat[1:] or dat)   # 첫 줄은 데움이라 빼되, 한 줄뿐이면 그 줄을 씀
    s_per = (sum(u) / len(u) + (sum(dd) / len(dd) if dd else 0.0)) if u else None
    s_per = s_per or None
    est = est_steps or c.get("steps_by_arm") or {}
    plan = {"returncode": res["returncode"], "s_per_step": round(s_per, 3) if s_per else None, "steps_per_s": round(1 / s_per, 3) if s_per else None,
            "log_lines": len(upd), "gpu_and_mem_now": mem,
            "hours_per_run": round(s_per * c["steps"] / 3600, 2) if s_per and c.get("steps") else None,
            "hours_by_arm": {k: round(s_per * v / 3600, 2) for k, v in est.items()} if s_per else None}
    print(json.dumps(plan, ensure_ascii=False, indent=1), flush=True)
    if res["returncode"] != 0:
        print("\n".join(Path(RUNS / f"{run_name(arm, policy, 0)}_smoke.log").read_text(errors="ignore").splitlines()[-30:]))
    shutil.rmtree(RUNS / f"{run_name(arm, policy, 0)}_smoke", ignore_errors=True)
    return plan


def start_queue(queue, c):
    """차례(list of (판, 정책, 학습 seed))를 곁 스레드에서 하나씩 — 셀은 바로 돌아오고 monitor() 로 본다."""
    if _STATE["thread"] is not None and _STATE["thread"].is_alive():
        log("이미 도는 중 — monitor() 로 보기, stop() 으로 멈추기")
        return
    _STATE["stop"] = False

    def work():
        for arm, pol, sd in queue:
            if _STATE["stop"]:
                break
            log(f"▶ {run_name(arm, pol, sd)} 시작")
            r = train_one(arm, pol, sd, c)
            _STATE["history"].append(r)
            log(f"■ {r['name']} 끝: 코드 {r['returncode']}, {r['hours']} 시간")
        log("차례 끝")

    t = threading.Thread(target=work, daemon=True)
    t.start()
    _STATE["thread"] = t


def status(queue):
    rows = []
    for arm, pol, sd in queue:
        n = run_name(arm, pol, sd)
        drun = DRIVE / "runs" / n
        ck = sorted(p.parent.name for p in (drun / "checkpoints").glob("*/SYNCED.json")) if (drun / "checkpoints").exists() else []
        st = "끝" if (drun / "DONE.json").exists() else ("도는 중" if _STATE["current"] == n else ("끊김(이어 하기 가능)" if ck else "아직"))
        rows.append(f"{n:24s} {st:14s} Drive 체크포인트 {', '.join(ck) or '-'}")
    print("\n".join(rows), flush=True)


def monitor(every=300, n=None):
    """지금 학습의 마지막 진행 줄을 every 초마다(셀을 멈춰도 학습은 계속)."""
    k = 0
    while _STATE["thread"] is not None and _STATE["thread"].is_alive() and (n is None or k < n):
        cur, lf = _STATE["current"], _STATE["log"]
        tail = _tail(lf, 1) if lf else []
        mem = sh("nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader", check=False, quiet=True).stdout.strip()
        log(f"{cur}: {tail[-1][-160:] if tail else '(시작 중)'} | GPU {mem}")
        k += 1
        time.sleep(every)
    log("지켜보기 끝(차례가 끝났거나 멈춤)")


def stop():
    _STATE["stop"] = True
    p = _STATE.get("proc")
    if p is not None and p.poll() is None:
        p.terminate()
    log("멈춤 요청 — 지금 학습은 마지막 체크포인트까지 Drive 에 있고, 다시 start_queue 하면 이어 함")


def finish(unassign=True):
    """Drive 쓰기를 비우고(flush) 런타임 연결을 끊는다(켜 두면 CU 가 계속 나감)."""
    try:
        from google.colab import drive
        drive.flush_and_unmount()
        log("Drive 비우기 끝")
    except Exception as e:  # noqa: BLE001
        log(f"Drive 비우기 실패: {e}")
    if unassign:
        from google.colab import runtime
        runtime.unassign()
