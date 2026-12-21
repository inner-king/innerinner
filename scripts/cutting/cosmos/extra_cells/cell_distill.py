# ── 경량 증류판(10-15): 윤곽 조건 하나, 4단계, 앞 93프레임만(이 판은 93프레임 전용). 모델을 따로 올린다 ──
import json, os, subprocess
base = json.loads((INPUTS / "spec_sim_home.json").read_text())
q = INPUTS / "spec_edge_distilled.json"
q.write_text(json.dumps({"name": "ep011_edge_distilled_f93", "prompt": base["prompt"], "video_path": "rgb.mp4", "guidance": 3,
                         "seed": 2025, "num_steps": 4, "max_frames": 93, "edge": {"control_weight": 1.0}}, indent=1))
RUN = time.strftime("%m%d_%H%M") + "_distill"
OUT_LOCAL, OUT_DRIVE = f"/content/cosmos_out/{RUN}", f"{DRIVE_DIR}/outputs/{RUN}"
os.makedirs(OUT_LOCAL, exist_ok=True)
cmd = [PY, "examples/inference.py", "-i", str(q), "-o", OUT_LOCAL, "--offload-guardrail-models", "--model=edge/distilled"]
env = os.environ | {"HF_TOKEN": TOKEN, "HF_HOME": "/content/hf_cache", "COSMOS_EXPERIMENTAL_CHECKPOINTS": "1", "PYTHONUNBUFFERED": "1"}
t0 = time.time()
with open(f"{OUT_LOCAL}/run.log", "w") as log:
    p = subprocess.Popen(cmd, cwd="/content/cosmos-transfer2.5", env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        log.write(line)
        if any(k in line for k in ("saved to", "rror", "uardrail", "Downloading", "Traceback")):
            print(f"[{(time.time() - t0) / 60:4.1f}분] {line.rstrip()[:200]}", flush=True)
    p.wait()
json.dump({"cmd": cmd, "exit": p.returncode, "minutes": round((time.time() - t0) / 60, 1)}, open(f"{OUT_LOCAL}/run_info.json", "w"), indent=1)
CC._copy(OUT_LOCAL, OUT_DRIVE)
print("끝: 종료 코드", p.returncode, f"{(time.time() - t0) / 60:.1f}분")
if p.returncode:
    print("".join(open(f"{OUT_LOCAL}/run.log").readlines()[-30:]))
