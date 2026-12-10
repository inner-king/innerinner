#!/bin/bash
# [12-10] 감자·돼지 Colab 꾸러미를 만들어 Drive colab_food/ 에 올린다(reports/92).
#   bash scripts/cutting/food_warp/upload_food.sh            # 꾸러미(sim/food_sim.tar) + 코드(code/) + 노트북
#   CODE_ONLY=1 bash scripts/cutting/food_warp/upload_food.sh  # 생성기·도우미 코드만(Colab 에서 F.update_code() 로 덮어씀)
# 꾸러미 = 저장소 꼴(robot.py 가 ROOT = 파일 위 3단계로 경로를 잡음) + 솔버 사본 <simfoundry root>(Colab 에서 ~/opt 로 복사):
#   scripts/cutting/food_warp/*.py, scripts/cutting/tofu_warp/{warp_tofu,render_w}.py, scripts/cutting/tofu_gs/{robot,gen_tofu_episode,gen_tofu_episode_v2}.py,
#   scripts/cutting/food/warp_fixes.py, third_party/arm_viewer_20261208/{arm_viewer,elrobot_mujoco},
#   reports/89_tofu_gs/{calib_top2/top_cam_refined.json, top_bg2/top_bg_raw.jpg, wrist_paste/*.png, top_bg/median_raw.jpg},
#   data/tofu_gs/wrist_index/, data/team_drive/8DoF_tofu_cut_20261208/recordings/tofu9_real_20261208{,_part2}/states.jsonl,
#   data/veg/shapes/{potato_k30t,pork_slab10}.{json,_occ.npz}
set -euo pipefail
cd "$(dirname "$0")/../../.."
DST=${DST:-gdrive:colab_food}
ST=outputs/colab_upload_food
rm -rf "$ST"
mkdir -p "$ST/code/food_warp" "$ST/sim"
cp scripts/cutting/food_warp/*.py "$ST/code/food_warp/"
cp scripts/cutting/food_warp/food_colab.py scripts/cutting/food_warp/food_keepalive.py "$ST/code/"
cp scripts/cutting/tofu_warp/vla/policy_server_tofu.py "$ST/code/food_warp/"   # 닫힌 고리 정책 서버(두부와 같은 것, 지시문은 판마다 받음)
cp scripts/vla/colab/requirements_lerobot_lock.txt "$ST/code/"
python3 - "$ST/code/manifest.json" <<'PY'
import hashlib, json, subprocess, sys, time
from pathlib import Path
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
fs = sorted(Path("scripts/cutting/food_warp").glob("*.py"))
d = {"uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S KST"), "git_commit": git("rev-parse", "HEAD"),
     "files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:12] for f in fs}}
Path(sys.argv[1]).write_text(json.dumps(d, ensure_ascii=False, indent=1))
print(json.dumps(d, ensure_ascii=False))
PY
if [ -z "${CODE_ONLY:-}" ]; then
  B="$ST/b"
  mkdir -p "$B/scripts/cutting/food_warp" "$B/scripts/cutting/tofu_warp" "$B/scripts/cutting/tofu_gs" "$B/scripts/cutting/food" "$B/third_party/arm_viewer_20261208" \
           "$B/reports/89_tofu_gs" "$B/data/tofu_gs" "$B/data/veg/shapes" "$B/opt"
  cp scripts/cutting/food_warp/*.py "$B/scripts/cutting/food_warp/"
  cp scripts/cutting/tofu_warp/{warp_tofu,render_w}.py "$B/scripts/cutting/tofu_warp/"
  cp scripts/cutting/tofu_gs/{robot,gen_tofu_episode,gen_tofu_episode_v2}.py "$B/scripts/cutting/tofu_gs/"
  cp scripts/cutting/food/warp_fixes.py "$B/scripts/cutting/food/"
  cp -r third_party/arm_viewer_20261208/arm_viewer third_party/arm_viewer_20261208/elrobot_mujoco "$B/third_party/arm_viewer_20261208/"
  for f in calib_top2/top_cam_refined.json top_bg2/top_bg_raw.jpg wrist_paste/paste_rgb.png wrist_paste/paste_mask.png top_bg/median_raw.jpg; do
    mkdir -p "$B/reports/89_tofu_gs/$(dirname "$f")"; cp "reports/89_tofu_gs/$f" "$B/reports/89_tofu_gs/$f"
  done
  cp -r data/tofu_gs/wrist_index "$B/data/tofu_gs/"
  for r in tofu9_real_20261208 tofu9_real_20261208_part2; do
    mkdir -p "$B/data/team_drive/8DoF_tofu_cut_20261208/recordings/$r"
    cp "data/team_drive/8DoF_tofu_cut_20261208/recordings/$r/states.jsonl" "$B/data/team_drive/8DoF_tofu_cut_20261208/recordings/$r/"
  done
  for s in potato_k30t pork_slab10; do cp "data/veg/shapes/$s.json" "data/veg/shapes/${s}_occ.npz" "$B/data/veg/shapes/"; done
  mkdir -p "$B/<simfoundry root>"   # 패키지만(맨 위 나머지는 원본 저장소를 가리키는 절대 경로 링크 — Colab tar 풀기가 거부, 12-10)
  cp -rL <simfoundry root>/simfoundry <simfoundry root>/FAST3_BASE.json "$B/<simfoundry root>/"
  if [ -n "$(find "$B" -type l)" ]; then echo "링크가 남음:"; find "$B" -type l; exit 1; fi
  find "$B" -name __pycache__ -type d -prune -exec rm -rf {} +
  python3 - "$B" <<'PY'
import hashlib, json, subprocess, sys, time
from pathlib import Path
b = Path(sys.argv[1])
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True).stdout.strip()
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:12]
d = {"uploaded_at": time.strftime("%Y-%m-%d %H:%M:%S KST"), "git_commit": git("rev-parse", "HEAD"),
     "sha": {p: h(p) for p in ("scripts/cutting/tofu_warp/warp_tofu.py", "scripts/cutting/tofu_warp/render_w.py", "scripts/cutting/food/warp_fixes.py",
                               "scripts/cutting/food_warp/gen_food_episode_w.py", "scripts/cutting/food_warp/warp_food.py")},
     "note": "두부 파일(warp_tofu·render_w·warp_fixes)은 올린 때의 사본(다른 도구가 고치는 중일 수 있음)"}
(b / "sim_manifest.json").write_text(json.dumps(d, ensure_ascii=False, indent=1))
print(json.dumps(d, ensure_ascii=False))
PY
  tar -cf "$ST/sim/food_sim.tar" -C "$B" .
  ls -la "$ST/sim/food_sim.tar"
  rclone copy "$ST/sim" "$DST/sim" --checksum -q
fi
rclone copy "$ST/code" "$DST/code" --checksum -q
python3 scripts/cutting/food_warp/make_food_notebook.py "$ST/nb" > /dev/null
rclone copy "$ST/nb" "gdrive_rw:Colab Notebooks" --ignore-existing -q   # 이미 있으면 그대로(사용자가 바꾼 GPU 설정 지킴)
echo "올림 $(date '+%F %T') → $DST (노트북: Colab Notebooks/food_L4.ipynb·food_A100.ipynb)"
