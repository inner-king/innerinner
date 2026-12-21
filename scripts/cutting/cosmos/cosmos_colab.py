"""Colab 에서 NVIDIA Cosmos-Transfer2.5 로 우리 시뮬 영상을 실사처럼 바꿔 보는 시험(10-14). 노트북 cosmos_transfer_colab.ipynb 가 부른다.

설치·실행은 공식 저장소(nvidia-cosmos/cosmos-transfer2.5, 커밋 2ff49d0 에 고정)의 docs/setup.md·inference.md 를 따른다.
- 모델은 그대로 쓴다(미세조정 없음). 입력 = 우리 RGB 영상 + 시뮬 깊이·물체 구분 영상 + 글 설명(spec JSON, export_inputs.py 가 만듦).
- 안전 필터(guardrail)는 켠 채로 둔다: NVIDIA Open Model License(2025-10-24 판) 2.1 — 비슷한 안전 장치 없이 끄면 사용 권리가 자동 종료.
  메모리를 아끼려고 필터 모델만 CPU 로 내린다(--offload-guardrail-models).
- CUDA 판: 드라이버 580 이상이면 저장소 기본(파이썬 3.13 + CUDA 13.0 + torch 2.9), 아니면 파이썬 3.10 + CUDA 12.8 + torch 2.7
  (flash-attn 2.7.3·transformer-engine 2.2 의 미리 빌드된 파일이 cp310 용만 있어서. 3.13 으로 cu128 을 깔면 소스 빌드로 빠짐 — 10-14 확인).
GPU 없는 부분(접근 권한 확인, spec 고르기, 미리보기)은 로컬에서도 돈다.
"""
import json
import os
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_URL = "https://github.com/nvidia-cosmos/cosmos-transfer2.5"
COMMIT = "2ff49d0717af02057ae79bc75c00fbff9da1b4e7"      # 10-14 에 읽고 확인한 판(2026-06-07). 저장소는 이제 최소 유지 보수만 함
# 사용 동의가 필요한(gated) 저장소 → 권한 확인에 쓸 파일. 셋 다 HF 웹페이지에서 사용자가 직접 동의해야 받아진다
GATED = {
    "nvidia/Cosmos-Transfer2.5-2B": "general/edge/61f5694b-0ad5-4ecd-8ad7-c8545627d125_ema_bf16.pt",   # 조건별 모델(각 약 5.5GB)
    "nvidia/Cosmos-Predict2.5-2B": "tokenizer.pth",                                                     # 영상 토크나이저(Wan2.1 VAE)
    "nvidia/Cosmos-Guardrail1": "face_blur_filter/Resnet50_Final.pth",                                  # 안전 필터
}
MIN_GPU_GB = 70          # 공식 표: 단일 GPU 추론 65.4GB → 80GB 카드(A100 80GB·H100)

# ── Cosmos 3(10-15 추가): NVIDIA/cosmos-framework 의 transfer(조건 영상→영상). Cosmos3-Nano(16B, 공식 GPU 메모리 32GB),
#    경량 Cosmos3-Edge(4B, 조건 변환 지원은 공식 문서에 없음 — 시험용). 둘 다 사용 동의 불필요(gated 아님).
#    안전 필터는 2.5 와 같은 nvidia/Cosmos-Guardrail1(같은 판) → HF_HOME 을 같이 쓰면 한 번만 받는다. 설치: 공식 setup.md 의 uv 방식
#    (파이썬 3.13, 드라이버 580 이상 cu130 권장 / 아니면 cu128), 학습 전용 묶음(-train) 대신 추론 묶음.
FW_URL = "https://github.com/NVIDIA/cosmos-framework.git"
FW_COMMIT = "7cfaf7854b2114eda5deb36250a7e8f00c64d69e"   # 10-15 에 읽고 우리 설정 파일을 인자 검사기로 확인한 판(1.2.2, 2026-10-12)


def sh(cmd, cwd=None, env=None, quiet=False):
    """셸 명령. quiet 면 실패할 때만 마지막 30줄을 보인다."""
    print(f"$ {cmd}", flush=True)
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True, capture_output=quiet)
    if p.returncode != 0:
        if quiet:
            print("\n".join((p.stdout + p.stderr).splitlines()[-30:]))
        raise RuntimeError(f"실패({p.returncode}): {cmd}")
    return p


def gpu_info():
    q = subprocess.run("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits",
                       shell=True, text=True, capture_output=True)
    if q.returncode != 0 or not q.stdout.strip():
        return None
    name, mem, drv = [s.strip() for s in q.stdout.strip().splitlines()[0].split(",")]
    return {"name": name, "mem_gb": round(float(mem) / 1024, 1), "driver": drv}


def cuda_choice(driver):
    """(uv extra, 파이썬 판). 드라이버 580 이상 = CUDA 13 지원."""
    return ("cu130", "3.13") if int(driver.split(".")[0]) >= 580 else ("cu128", "3.10")


def check_gpu(min_gb=MIN_GPU_GB):
    g = gpu_info()
    if g is None:
        raise RuntimeError("GPU 가 없습니다. 런타임 유형을 A100(고용량 RAM = 80GB 판) 또는 H100 으로 바꾸세요.")
    extra, py = cuda_choice(g["driver"])
    print(f"GPU {g['name']} {g['mem_gb']}GB, 드라이버 {g['driver']} → 설치 판: {extra}·파이썬 {py}")
    if g["mem_gb"] < min_gb:
        raise RuntimeError(f"GPU 메모리 {g['mem_gb']}GB < {min_gb}GB. Cosmos-Transfer2.5-2B 는 약 65GB 가 필요합니다 "
                           f"(A100 은 '고용량 RAM' 을 켜야 80GB 판, L4·T4·A100 40GB 는 안 됨).")
    if extra == "cu128" and tuple(int(x) for x in g["driver"].split(".")[:2]) < (570, 124):
        print("⚠️ 드라이버가 공식 권장(570.124.06 이상)보다 낮습니다. CUDA 12.x 하위 호환으로 대개 돌지만, 설치 확인에서 GPU 가 안 잡히면 런타임을 바꾸세요.")
    return g


def hf_token():
    """Colab 보안 비밀 HF_TOKEN → 환경 변수 HF_TOKEN → 로컬 ~/.cache/huggingface/token 순서."""
    tok = None
    try:
        from google.colab import userdata
        tok = userdata.get("HF_TOKEN")
    except Exception:
        pass
    tok = tok or os.environ.get("HF_TOKEN")
    f = Path.home() / ".cache/huggingface/token"
    if not tok and f.exists():
        tok = f.read_text().strip()
    if not tok:
        raise RuntimeError("HF_TOKEN 이 없습니다. 왼쪽 열쇠 아이콘(보안 비밀)에 HF_TOKEN(Read 권한 토큰)을 넣고 '노트북 액세스'를 켜세요.")
    return tok


def check_access(token):
    """사용 동의가 필요한 저장소 셋에 이 토큰 계정이 접근할 수 있는지(파일 머리만 요청, 내려받지 않음)."""
    ok = True
    for repo, f in GATED.items():
        req = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/main/{f}", method="HEAD",
                                     headers={"Authorization": f"Bearer {token}"})
        try:
            code = urllib.request.urlopen(req, timeout=30).status
        except urllib.error.HTTPError as e:
            code = e.code
        good = code in (200, 302, 307)
        ok &= good
        print(f"{'✅' if good else '🔴'} {repo} ({code})" + ("" if good else f" → https://huggingface.co/{repo} 에서 로그인 후 사용 동의"))
    return ok


def install(dst="/content/cosmos-transfer2.5", driver=None):
    """공식 setup.md 의 uv 방식(Colab 은 Docker 불가). 10~20분(첫 회). 이미 깔려 있으면 확인만."""
    dst = Path(dst)
    extra, py = cuda_choice(driver or gpu_info()["driver"])
    sh("apt-get -qq update && apt-get -qq install -y git-lfs ffmpeg libx11-dev > /dev/null", quiet=True)
    if not (dst / ".git").exists():
        sh(f"GIT_LFS_SKIP_SMUDGE=1 git clone -q {REPO_URL} {dst}")      # 예시 영상(LFS)은 안 받음 — 추론에 필요 없음
    sh(f"git -C {dst} checkout -q {COMMIT}")
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    if not Path(uv).exists():
        sh("curl -LsSf https://astral.sh/uv/install.sh | sh", quiet=True)
    env = os.environ | {"UV_LINK_MODE": "copy"}
    sh(f"{uv} python install {py}", cwd=dst, env=env, quiet=True)
    t0 = time.time()
    sh(f"{uv} sync --extra={extra} --python {py}", cwd=dst, env=env, quiet=True)
    print(f"패키지 설치 {time.time() - t0:.0f}s")
    pyx = dst / ".venv/bin/python"
    sh(f'{pyx} -c "import torch; print(\'torch\', torch.__version__, \'CUDA\', torch.version.cuda, \'GPU\', torch.cuda.is_available())"')
    return str(pyx)


def pick_specs(inputs_dir, runs=None, max_frames=None):
    """inputs_dir 의 spec_*.json 중 runs(예: ["sim_home", "auto_home"]) 순서로. max_frames 를 주면 앞 그 프레임만 하는 사본(spec_*_q.json)."""
    inputs_dir = Path(inputs_dir)
    meta = json.loads((inputs_dir / "meta.json").read_text())
    files = [inputs_dir / s for s in meta["specs"]]
    if runs:
        by = {f.stem.removeprefix("spec_"): f for f in files}
        missing = [r for r in runs if r not in by]
        if missing:
            raise ValueError(f"없는 조합 {missing}. 있는 것: {list(by)}")
        files = [by[r] for r in runs]
    if max_frames:
        out = []
        for f in files:
            s = json.loads(f.read_text())
            s["max_frames"], s["name"] = int(max_frames), s["name"] + f"_f{max_frames}"
            q = f.with_name(f.stem + "_q.json")
            q.write_text(json.dumps(s, indent=1, ensure_ascii=False))
            out.append(q)
        files = out
    for f in files:
        s = json.loads(f.read_text())
        print(f"- {s['name']}: 조건 {[k for k in ('edge', 'vis', 'depth', 'seg') if k in s]}, 프레임 {s.get('max_frames', meta['frames'])}")
    return files


def _flag(pyx, repo, name):
    """inference.py --help 에서 실제 옵션 이름 찾기(tyro 는 보통 - 로 잇지만 판에 따라 _ 일 수 있어서)."""
    h = subprocess.run([pyx, "examples/inference.py", "--help"], cwd=repo, text=True, capture_output=True).stdout
    for cand in (f"--{name.replace('_', '-')}", f"--{name}"):
        if cand in h:
            return cand
    return None


def run(pyx, repo, spec_files, out_local, out_drive=None, token=None, hf_home="/content/hf_cache", offload=True, extra_args=(), extra_env=None):
    """Cosmos-Transfer2.5: 한 프로세스로 여러 spec 을 차례로(모델은 한 번만 올림). 진행 줄만 보이고 전체 로그는 out_local/run.log.
    out_drive 를 주면 1분마다 끝난 결과를 Drive 로 복사(런타임이 끊겨도 남게). extra_args/extra_env: 증류판 등(--model=edge/distilled)."""
    cmd = [pyx, "examples/inference.py", "-i", *map(str, spec_files), "-o", str(out_local)]
    if offload:
        fl = _flag(pyx, repo, "offload_guardrail_models")
        if fl:
            cmd.append(fl)
        else:
            print("⚠️ --offload-guardrail-models 옵션을 못 찾아 빼고 돌립니다(메모리 부족이면 이 판의 --help 를 확인)")
    cmd += list(extra_args)
    env = os.environ | {"HF_TOKEN": token or hf_token(), "HF_HOME": hf_home, "PYTHONUNBUFFERED": "1"} | (extra_env or {})
    keep = ("Generating chunk", "saved to", "Error", "error", "Traceback", "guardrail", "Guardrail", "Downloading", "out of memory",
            "Loading the multicontrol", "Processing")
    names = [json.loads(Path(f).read_text())["name"] for f in spec_files]
    return _run_cmd(cmd, repo, env, out_local, out_drive, keep, names, lambda o, n: o / f"{n}.mp4", {"model": "Cosmos-Transfer2.5-2B", "commit": COMMIT})


def _run_cmd(cmd, cwd, env, out_local, out_drive, keep, names, out_of, info_extra):
    """공통: 명령 실행 + 진행 줄 보이기 + run.log + 1분마다 Drive 복사 + run_info.json(조합마다 끝난 시각 포함)."""
    out_local = Path(out_local)
    out_local.mkdir(parents=True, exist_ok=True)
    print("$ " + " ".join(map(str, cmd)), flush=True)
    t0 = time.time()
    stop = threading.Event()
    done_at = {}

    def sync():
        while not stop.wait(60):
            for n in names:
                if n not in done_at and out_of(out_local, n).exists():
                    done_at[n] = round((time.time() - t0) / 60, 1)
            _copy(out_local, out_drive)
    th = threading.Thread(target=sync, daemon=True)
    th.start()
    with open(out_local / "run.log", "w") as log:
        p = subprocess.Popen(list(map(str, cmd)), cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        last = time.time()
        for line in p.stdout:
            log.write(line)
            log.flush()
            if any(k in line for k in keep):
                print(f"[{(time.time() - t0) / 60:5.1f}분] {line.rstrip()[:220]}", flush=True)
                last = time.time()
            elif time.time() - last > 120:
                print(f"[{(time.time() - t0) / 60:5.1f}분] … {line.rstrip()[:160]}", flush=True)
                last = time.time()
        p.wait()
    stop.set()
    for n in names:
        f = out_of(out_local, n)
        if n not in done_at and f.exists():
            done_at[n] = round((f.stat().st_mtime - t0) / 60, 1)
    made = {n: out_of(out_local, n).exists() for n in names}
    info = {"cmd": list(map(str, cmd)), "exit": p.returncode, "minutes": round((time.time() - t0) / 60, 1), "done_at_min": done_at,
            "gpu": gpu_info(), "outputs": made} | info_extra
    (out_local / "run_info.json").write_text(json.dumps(info, indent=1, ensure_ascii=False))
    _copy(out_local, out_drive)
    print(f"끝: 종료 코드 {p.returncode}, {info['minutes']}분, 결과 {made}, 끝난 시각(분) {done_at}")
    if p.returncode != 0:
        print("마지막 로그 30줄:\n" + "".join(open(out_local / "run.log").readlines()[-30:]))
    return info


def disk_free_gb(path="/content"):
    return round(shutil.disk_usage(path if Path(path).exists() else "/").free / 1e9, 1)


def install3(dst="/content/cosmos-framework", driver=None):
    """Cosmos 3 실행 도구(cosmos-framework) 설치: 공식 setup.md 의 uv 방식, 파이썬 3.13. 10~20분(첫 회). 이미 깔려 있으면 확인만.
    돌려주는 값: {"py": 파이썬 경로, "ld_clear": LD_LIBRARY_PATH 를 비워야 하는지} — 공식 문서는 비우라고 하지만(NGC 컨테이너의
    libtorch 충돌) Colab 은 드라이버 라이브러리 경로가 들어 있을 수 있어 둘 다 시험해 GPU 가 잡히는 쪽을 쓴다."""
    dst = Path(dst)
    group = "cu130" if int((driver or gpu_info()["driver"]).split(".")[0]) >= 580 else "cu128"
    sh("apt-get -qq update && apt-get -qq install -y --no-install-recommends git-lfs ffmpeg libgl1 libglib2.0-0 libx11-dev libxcb1 > /dev/null",
       quiet=True)
    if not (dst / ".git").exists():
        sh(f"GIT_LFS_SKIP_SMUDGE=1 git clone -q {FW_URL} {dst}")
    sh(f"git -C {dst} checkout -q {FW_COMMIT}")
    uv = shutil.which("uv") or str(Path.home() / ".local/bin/uv")
    if not Path(uv).exists():
        sh("curl -LsSf https://astral.sh/uv/install.sh | sh", quiet=True)
    env = os.environ | {"UV_LINK_MODE": "copy"}
    sh(f"{uv} python install 3.13", cwd=dst, env=env, quiet=True)
    t0 = time.time()
    sh(f"{uv} sync --all-extras --group={group} --python 3.13", cwd=dst, env=env, quiet=True)
    print(f"패키지 설치({group}) {time.time() - t0:.0f}s")
    pyx = str(dst / ".venv/bin/python")
    test = "import torch, cosmos_framework; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
    for ld_clear in (False, True):
        e = os.environ.copy()
        if ld_clear:
            e["LD_LIBRARY_PATH"] = ""
        r = subprocess.run([pyx, "-c", test], cwd=dst, env=e, text=True, capture_output=True)
        print(f"확인(LD_LIBRARY_PATH {'비움' if ld_clear else '그대로'}): {(r.stdout or r.stderr).strip().splitlines()[-1] if (r.stdout or r.stderr) else ''}")
        if r.returncode == 0 and r.stdout.strip().endswith("True"):
            return {"py": pyx, "ld_clear": ld_clear, "group": group}
    raise RuntimeError("설치는 됐지만 torch 가 GPU 를 못 잡습니다. 위 확인 줄을 보내 주세요.")


def run3(inst, repo, spec_files, out_local, out_drive=None, token=None, ckpt="Cosmos3-Nano", hf_home="/content/hf_cache", offload=True):
    """Cosmos 3 transfer: 한 프로세스로 여러 spec(모델 한 번 올림). 결과는 out_local/<이름>/vision.mp4 → <이름>.mp4 로도 복사
    (2.5 결과와 같은 모양이라 check_outputs.py·미리보기를 그대로 쓴다). 안전 필터는 켠 채, 필터 모델만 CPU 로."""
    cmd = [inst["py"], "-m", "cosmos_framework.scripts.inference", "--parallelism-preset=latency", "-i", *map(str, spec_files),
           "-o", str(out_local), "--checkpoint-path", ckpt]
    if offload:
        cmd.append("--offload-guardrail-models")
    env = os.environ | {"HF_TOKEN": token or hf_token(), "HF_HOME": hf_home, "PYTHONUNBUFFERED": "1",
                        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    if inst.get("ld_clear"):
        env["LD_LIBRARY_PATH"] = ""
    keep = ("rror", "Traceback", "out of memory", "uardrail", "ownload", "Saved", "saved", "status", "Sample", "sample ", "Loading checkpoint")
    names = [json.loads(Path(f).read_text())["name"] for f in spec_files]
    info = _run_cmd(cmd, repo, env, out_local, out_drive, keep, names, lambda o, n: o / n / "vision.mp4",
                    {"model": ckpt, "framework_commit": FW_COMMIT})
    for n in names:                                                      # <이름>/vision.mp4 → <이름>.mp4
        src = Path(out_local) / n / "vision.mp4"
        if src.exists():
            shutil.copy2(src, Path(out_local) / f"{n}.mp4")
    _copy(out_local, out_drive)
    return info


def free_disk(paths):
    """다음 단계 전에 디스크 비우기(결과는 이미 Drive 에 있음)."""
    for p in paths:
        p = Path(p)
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
            print(f"지움: {p}")
    print(f"남은 디스크 {disk_free_gb()}GB")


def _copy(src, dst):
    if not dst:
        return
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in Path(src).rglob("*"):
        if f.is_file():
            t = dst / f.relative_to(src)
            if not t.exists() or t.stat().st_size != f.stat().st_size:
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, t)


def read_frames(path, idx):
    import cv2
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    out = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, min(i, n - 1))
        ok, fr = cap.read()
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None)
    cap.release()
    return out, n


def preview(inputs_dir, out_dir, names=None, at=(0.15, 0.5, 0.85, 1.0), width=480):
    """줄 = 시점, 칸 = 시뮬 RGB | 결과들. out_dir/preview.jpg 로 저장하고 경로를 돌려준다."""
    import numpy as np
    from PIL import Image, ImageDraw
    inputs_dir, out_dir = Path(inputs_dir), Path(out_dir)
    meta = json.loads((inputs_dir / "meta.json").read_text())
    N = meta["frames"]
    idx = [min(N - 1, int(a * (N - 1))) for a in at]
    vids = [("sim(input)", inputs_dir / "rgb.mp4")]
    for f in sorted(out_dir.glob("*.mp4")):
        if "_control_" in f.name or "_mask_" in f.name or (names and f.stem not in names):
            continue
        vids.append((f.stem, f))
    cols = []
    for lab, path in vids:
        frs, n = read_frames(path, idx)
        h = int(width * 3 / 4)
        tiles = [np.asarray(Image.fromarray(fr).resize((width, h))) if fr is not None else np.zeros((h, width, 3), np.uint8) for fr in frs]
        col = np.concatenate(tiles, 0)
        im = Image.fromarray(col)
        ImageDraw.Draw(im).text((6, 4), f"{lab} ({n}f)", fill=(255, 255, 0))
        cols.append(np.asarray(im))
    sheet = Image.fromarray(np.concatenate(cols, 1))
    p = out_dir / "preview.jpg"
    sheet.save(p, quality=88)
    print(f"미리보기: {p} (줄 = 프레임 {idx})")
    return p
