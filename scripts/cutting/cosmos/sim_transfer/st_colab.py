"""Colab 쪽: Cosmos3-Nano-Sim-Transfer 시험(이슈 inner-king/innerinner#2, 12-11).

셀에서:
  import sys; sys.path.insert(0, "/content/st_r1"); import st_colab as ST
  inst = ST.install()            # cosmos-framework(main) + uv sync, 10~20분
  ST.download()                  # 모델 31.9 GB + 토크나이저 + VAE
  ST.run(["t1_ep011_edge_s2025"])  # 이름 목록(없으면 jobs.json 전체). 한 프로세스에 모아 모델은 한 번만 올림
결과: /content/st_out/<이름>/vision.mp4, 시간 기록 /content/st_out/timing.json → Drive 로 복사(DRIVE_OUT).
공식 안내: NVIDIA/cosmos skills/cosmos3-inference-simulation-transfer/SKILL.md (12-11 읽음). 기본은 eager(컴파일 없음).
"""
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ST = Path(__file__).resolve().parent                 # /content/st_r1 (Drive 에서 복사해 온 묶음)
FW = Path("/content/cosmos-framework")
HF_HOME = "/content/hf_cache"
OUT = Path("/content/st_out")
DRIVE_OUT = os.environ.get("ST_DRIVE_OUT", "/content/drive/MyDrive/cutting-vla/cosmos/sim_transfer_r1/outputs")
SKILL_RAW = "https://raw.githubusercontent.com/NVIDIA/cosmos/main/skills/cosmos3-inference-simulation-transfer/assets/sample_args.json"


def sh(cmd, cwd=None, env=None, quiet=False):
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=env, text=True, capture_output=quiet)
    if p.returncode:
        raise RuntimeError(f"실패({p.returncode}): {cmd}\n{(p.stdout or '')[-2000:]}\n{(p.stderr or '')[-2000:]}")
    return p


def gpu():
    q = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader", quiet=True).stdout.strip()
    name, mem, drv = [x.strip() for x in q.split(",")]
    return {"name": name, "mem_gb": round(int(mem.split()[0]) / 1024), "driver": drv}


def hf_token():
    """환경 변수 → ~/.cache/huggingface/token(Colab CLI 로 올린 파일) → Colab 보안 비밀 순서. 값은 출력하지 않는다."""
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"]
    f = Path.home() / ".cache/huggingface/token"
    if f.exists():
        return f.read_text().strip()
    try:
        from google.colab import userdata
        return userdata.get("HF_TOKEN")
    except Exception:
        return None


def install():
    """공식 setup.md: Python 3.13 + uv sync --locked --all-extras --group cu130-train(드라이버 580 이상) 또는 cu128-train."""
    g = gpu()
    print("GPU", g)
    group = "cu130-train" if int(g["driver"].split(".")[0]) >= 580 else "cu128-train"
    sh("apt-get -qq update && apt-get -qq install -y --no-install-recommends git-lfs ffmpeg libgl1 libglib2.0-0 libx11-dev libxcb1 > /dev/null",
       quiet=True)
    if not (FW / ".git").exists():
        sh(f"GIT_LFS_SKIP_SMUDGE=1 git clone -q https://github.com/NVIDIA/cosmos-framework.git {FW}")
    commit = sh(f"git -C {FW} rev-parse HEAD", quiet=True).stdout.strip()
    uvx = shutil.which("uvx") or str(Path.home() / ".local/bin/uvx")
    if not Path(uvx).exists():
        sh("curl -LsSf https://astral.sh/uv/install.sh | sh", quiet=True)
    env = os.environ | {"UV_LINK_MODE": "copy"}
    t0 = time.time()
    sh(f"{uvx} --from uv==0.11.29 uv sync --locked --python 3.13 --all-extras --group {group}", cwd=FW, env=env)
    print(f"설치 {group} {time.time() - t0:.0f}s, framework {commit[:9]}")
    py = str(FW / ".venv/bin/python")
    test = "import torch, cosmos_framework; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
    for ld_clear in (False, True):
        e = os.environ.copy()
        if ld_clear:
            e["LD_LIBRARY_PATH"] = ""
        r = subprocess.run([py, "-c", test], cwd=FW, env=e, text=True, capture_output=True)
        last = (r.stdout or r.stderr).strip().splitlines()[-1:] or [""]
        print(f"확인(LD_LIBRARY_PATH {'비움' if ld_clear else '그대로'}): {last[0]}")
        if r.returncode == 0 and r.stdout.strip().endswith("True"):
            inst = {"py": py, "ld_clear": ld_clear, "group": group, "commit": commit, "gpu": g}
            (OUT).mkdir(parents=True, exist_ok=True)
            (OUT / "install.json").write_text(json.dumps(inst, indent=1))
            return inst
    raise RuntimeError("torch 가 GPU 를 못 잡음")



def patch_shallow_root():
    """12-11: /content/cosmos-framework 는 경로가 얕아 모듈 맨 위의 Path(__file__).resolve().parents[7] 이 IndexError
    (lidar_paths.py 등, 원래 더 깊은 내부 저장소 경로를 가정). 범위를 넘으면 맨 위(/)로 가게 고친다. 여러 번 해도 같음."""
    pat = re.compile(r"Path\(__file__\)\.resolve\(\)\.parents\[([5-9])\]")
    n = 0
    for f in (FW / "cosmos_framework").rglob("*.py"):
        t = f.read_text()
        if pat.search(t):
            f.write_text(pat.sub(lambda m: f"(lambda _p: _p.parents[min({m.group(1)}, len(_p.parents) - 1)])(Path(__file__).resolve())", t))
            n += 1
    print("얕은 경로 고침", n, "파일")
    return n

def download():
    """모델·토크나이저·VAE 를 HF 캐시로. 경로는 /content/st_out/paths.json."""
    inst = json.loads((OUT / "install.json").read_text())
    hf = str(Path(inst["py"]).parent / "hf")
    env = os.environ | {"HF_HOME": HF_HOME, "HF_TOKEN": hf_token() or "", "HF_HUB_ENABLE_HF_TRANSFER": "0", "HF_XET_HIGH_PERFORMANCE": "1"}
    t0 = time.time()
    ck = sh(f"{hf} download nvidia/Cosmos3-Nano-Sim-Transfer --revision main --exclude 'assets/*'", env=env, quiet=True).stdout.strip().splitlines()[-1]
    tok = sh(f"{hf} download nvidia/Cosmos3-Nano --revision e59a53c25979a090fa8706c9acc0c254a6e89b92 --include 'text_tokenizer/*'",
             env=env, quiet=True).stdout.strip().splitlines()[-1]
    vae = sh(f"{hf} download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --revision 921dbaf3f1674a56f47e83fb80a34bac8a8f203e",
             env=env, quiet=True).stdout.strip().splitlines()[-1]
    sh(f"curl -sSfL {SKILL_RAW} -o {OUT}/sample_args.json")
    paths = {"ckpt": ck, "tok": tok + "/text_tokenizer", "vae": vae, "defaults": str(OUT / "sample_args.json"),
             "minutes": round((time.time() - t0) / 60, 1)}
    (OUT / "paths.json").write_text(json.dumps(paths, indent=1))
    print(paths)
    return paths


def write_requests(names=None):
    """jobs.json → 요청 JSON(공식 prepare_hf_sample.py 와 같은 꼴). 경로는 절대 경로."""
    jobs = json.loads((ST / "jobs.json").read_text())
    if names:
        jobs = [j for j in jobs if j["name"] in names]
    defaults = json.loads((OUT / "sample_args.json").read_text())
    rq = OUT / "requests"
    rq.mkdir(parents=True, exist_ok=True)
    files = []
    for j in jobs:
        n = j["frames"]
        window = n if n % 4 == 1 else 4 * ((n - 1) // 4 + 1) + 1     # 4k+1 처리 창(공식 example1: 600장 → 601)
        r = {**defaults, "name": j["name"], "model_mode": "video2video", "prompt": (ST / j["prompt"]).read_text(),
             "fps": j["fps"], "num_frames": window, "num_video_frames_per_chunk": window, "max_frames": n,
             "aspect_ratio": j["aspect"], "seed": j["seed"], "vision_path": str(ST / j["vision"])}
        if j["control"] == "edge":
            r["edge"] = {"preset_edge_threshold": "medium"}
        else:
            r["blur"] = {"preset_blur_strength": "medium"}
        f = rq / f"{j['name']}.json"
        f.write_text(json.dumps(r, indent=1))
        files.append(f)
    return jobs, files


START = re.compile(r"Saved sample args to '.*/([^/']+)/sample_args\.json'")


def run(names=None, optimized=False, extra=()):
    """한 프로세스로 여러 요청. 표본마다 시작(로그 줄)·끝(sample_outputs.json 생김) 시각을 재서 timing.json 에 쓴다."""
    patch_shallow_root()
    inst = json.loads((OUT / "install.json").read_text())
    P = json.loads((OUT / "paths.json").read_text())
    jobs, files = write_requests(names)
    tag = "opt" if optimized else "eager"
    od = OUT / tag
    od.mkdir(parents=True, exist_ok=True)
    over = ["model.config.tokenizer.bucket_name=", "model.config.tokenizer.object_store_credential_path_pretrained=",
            f"model.config.tokenizer.vae_path={P['vae']}", "model.config.vlm_config.tokenizer.config_variant=hf",
            f"model.config.vlm_config.tokenizer.pretrained_model_name={P['tok']}", "model.config.vlm_config.pretrained_weights.enabled=False",
            "model.config.teacher_forcing_frames_per_chunk=1", "model.config.kv_cache_dtype=null"]
    cmd = [inst["py"], "-m", "cosmos_framework.scripts.inference", "-i", *map(str, files), "-o", str(od),
           "--checkpoint-path", P["ckpt"], "--config-file", f"{P['ckpt']}/config.json", "--credential-path", "",
           "--experiment-overrides", *over, "--defaults-file", P["defaults"], "--autoregressive=True",
           "--cp-size", "1", "--cfgp-size", "1", "--dp-shard-size", "1", "--dp-replicate-size", "1",
           "--num-outputs", "1", "--max-num-seqs", "1", "--num-steps", "4", "--guidance", "1", "--control-guidance", "1",
           "--kv-cache-inference-size", "0", "--attention-sink-size", "0", "--no-condition-stream-encode", "--no-diffusion-cache",
           "--prompt-upsampling=False", "--offload-guardrail-models", "--keep-going", *extra]
    cmd += (["--use-torch-compile", "--use-cuda-graphs", "--cuda-graph-scope", "block", "--compiled-region", "language",
             "--ar-post-saturation-mode", "default"] if optimized else ["--no-use-torch-compile", "--no-use-cuda-graphs"])
    env = os.environ | {"HF_HOME": HF_HOME, "HF_TOKEN": hf_token() or "", "PYTHONUNBUFFERED": "1", "COSMOS_INTERNAL": "0",
                        "COSMOS_TRAINING": "1", "WANDB_MODE": "disabled", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    env.pop("PYTHONPATH", None)
    env.pop("COSMOS_DISTILLATION_IMPL", None)
    if inst.get("ld_clear"):
        env["LD_LIBRARY_PATH"] = ""
    log = open(od / f"log_{int(time.time())}.txt", "w")
    t_proc = time.time()
    p = subprocess.Popen(cmd, cwd=FW, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    starts, timing = {}, json.loads((od / "timing.json").read_text()) if (od / "timing.json").exists() else {}
    keep = ("rror", "Traceback", "out of memory", "uardrail", "Saved", "status", "Loading checkpoint", "Loaded")
    for line in p.stdout:
        log.write(line)
        log.flush()
        m = START.search(line)
        if m:
            starts[m.group(1)] = time.time()
        if any(k in line for k in keep):
            print(line.rstrip()[:300])
        for n, t0 in list(starts.items()):
            so = od / n / "sample_outputs.json"
            if so.exists() and n not in timing:
                j = next(x for x in jobs if x["name"] == n)
                sec = time.time() - t0
                timing[n] = {"sec": round(sec, 1), "frames": j["frames"], "s_per_frame": round(sec / j["frames"], 3),
                             "status": json.loads(so.read_text()).get("status", "?"), "gpu": inst["gpu"]["name"], "mode": tag}
                print("시간", n, timing[n])
                (od / "timing.json").write_text(json.dumps(timing, indent=1))
                _to_drive(od, n)
    p.wait()
    print(f"프로세스 {time.time() - t_proc:.0f}s, 종료 코드 {p.returncode}")
    (od / "timing.json").write_text(json.dumps(timing, indent=1))
    _to_drive(od, None)
    return timing


def _to_drive(od, name):
    d = Path(DRIVE_OUT) / od.name
    try:
        d.mkdir(parents=True, exist_ok=True)
        if name:
            for f in (od / name).glob("*"):
                if f.is_file():
                    (d / name).mkdir(exist_ok=True)
                    shutil.copy2(f, d / name / f.name)
        for f in od.glob("*.json"):
            shutil.copy2(f, d / f.name)
        for f in od.glob("log_*.txt"):
            shutil.copy2(f, d / f.name)
    except Exception as e:  # Drive 가 안 붙어 있어도 생성은 계속
        print("Drive 복사 실패:", e)
