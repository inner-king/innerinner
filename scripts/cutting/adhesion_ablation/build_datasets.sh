#!/bin/bash
# 칼 접착 실험(2026-11-28) — 판마다 썰기+떼기를 잇고(merge), 짝 맞춰 고르고(select), LeRobot 데이터셋으로(teammate 변환기). 계획 3-3절.
#   ARMS="A0 A1" EXTRA="A1c" N=100 bash scripts/cutting/adhesion_ablation/build_datasets.sh
#   → Data/adh/lerobot/adh_<판>/ (LeRobot v3: observation.images.front·wrist 224, observation.state 9, action 9, 10 fps)
# EXTRA 의 A1c = A1 데이터에서 떼기를 뺀 판(같은 seed). 다 만든 뒤 판마다 에피소드·프레임 수를 Data/adh/lerobot/summary.json 에.
set -eu
cd "$(dirname "$0")/../../.."
source scripts/cutting/adhesion_ablation/common.sh
ARMS=${ARMS:-"A0 A1"}
EXTRA=${EXTRA:-"A1c"}
N=${N:-100}
dirs=()
for arm in $ARMS; do
  ls -d $ADH/runs/$arm/c* > /dev/null
  $LR scripts/cutting/adhesion_ablation/merge_episodes.py merge --src $ADH/runs/$arm/c* --out $ADH/merged/$arm | tail -1 | cut -c1-400
  dirs+=($ADH/merged/$arm)
done
for x in $EXTRA; do
  case $x in
    A1c) $LR scripts/cutting/adhesion_ablation/merge_episodes.py merge --src $ADH/runs/A1/c* --out $ADH/merged/A1c --cut_only | tail -1 | cut -c1-400 ;;
    *) echo "모르는 EXTRA $x"; exit 2 ;;
  esac
  dirs+=($ADH/merged/$x)
done
$LR scripts/cutting/adhesion_ablation/merge_episodes.py select --dirs "${dirs[@]}" --n $N
mkdir -p $ADH/lerobot
for d in "${dirs[@]}"; do
  arm=$(basename $d)
  tmp=$ADH/lerobot/_tmp_$arm
  rm -rf $tmp $ADH/lerobot/adh_$arm
  $LR scripts/cutting/policy/food_npz_to_lerobot.py --list $d/accepted.txt --root $tmp --kinds image --vcodec h264 --task "$TASK" 2>&1 | grep -E "episodes|image " | tail -2
  mv $tmp/tofu_image $ADH/lerobot/adh_$arm && rm -rf $tmp
  cp $d/accepted.txt $ADH/lerobot/adh_$arm/meta/accepted_npz.txt
done
$LR - "$ADH" "${dirs[@]}" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); out = {}
for d in sys.argv[2:]:
    arm = Path(d).name
    info = json.loads((root / "lerobot" / f"adh_{arm}" / "meta" / "info.json").read_text())
    man = json.loads((Path(d) / "manifest.json").read_text())
    acc = [l for l in (Path(d) / "accepted.txt").read_text().split() if l]
    out[arm] = {"episodes": info["total_episodes"], "frames": info["total_frames"], "made": man["n"], "accepted_all": man["accepted"],
                "picked": len(acc), "reject_counts": man["reject_counts"], "glued_mean": man["glued_mean"]}
(root / "lerobot" / "summary.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
EOF
