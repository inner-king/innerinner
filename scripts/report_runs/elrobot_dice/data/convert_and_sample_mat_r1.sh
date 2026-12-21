#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Convert the 156 regenerated mat_r1 demonstrations into LeRobot datasets under
# ${LOGS}/onearm_dice_policy/train_mat_r1 via existing train_prep_r2.sh,
# verify seed-for-seed split identity + E_s==30.0 + episode/frame count comparison vs train_main,
# write dataset_material_provenance.json sidecar, and export 1 sample MP4 + 800px GIF +
# original-vs-new first-frame comparison PNG (no text overlays) per background.
#
# Usage:
#   convert_and_sample_mat_r1.sh [--dry-run] [SEL0 SEL1]
set -euo pipefail

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
  DRY_RUN=1
  shift
fi

WT=${MAT_WT:-${REPO}}
DEMO_SHA="4d071e910ab17ce590aab5da188ce34126aaecfd"
DEMO_SHA7=${DEMO_SHA:0:7}
DEMOS=${LOGS}/one_arm_elrobot/dice_runner/demos
D0="$DEMOS/demo_${DEMO_SHA7}_kitchen_mesh_v5b_visual_mat_r1"
D1="$DEMOS/demo_${DEMO_SHA7}_kitchen_p1_v5b_visual_mat_r1"
ORIG_RB=${LOGS}/onearm_dice_policy/train_main
NEW_RB=${LOGS}/onearm_dice_policy/train_mat_r1
TRAIN_PREP=${LOGS}/onearm_dice_policy/train_main/train_prep_r2.sh
SEEDS_JSON=${LOGS}/one_arm_elrobot/dice_runner/mat_r1_seeds.json
PY=${CONDA}/envs/simfoundry/bin/python
FFMPEG=${CONDA}/envs/simfoundry/bin/ffmpeg
FFPROBE=${CONDA}/envs/simfoundry/bin/ffprobe

latest_sel() {
  [ -d "$1/selection" ] || return 0
  find "$1/selection" -maxdepth 1 -type f -name 'selection_*.json' 2>/dev/null | sort | tail -n 1
}

SEL0=${1:-$(latest_sel "$D0")}
SEL1=${2:-$(latest_sel "$D1")}

if [ "$DRY_RUN" -eq 1 ]; then
  echo "DRY-RUN convert_and_sample_mat_r1.sh"
  echo "  WT=$WT (DEMO_SHA=$DEMO_SHA)"
  echo "  D0=$D0  SEL0=${SEL0:-<pending>}"
  echo "  D1=$D1  SEL1=${SEL1:-<pending>}"
  echo "  NEW_RB=$NEW_RB (ORIG_RB=$ORIG_RB)"
  echo "  cmd: TP_WT=$WT TP_EVAL_SHA=$DEMO_SHA TP_DEMO_SHA7=$DEMO_SHA7 TP_RB=$NEW_RB bash $TRAIN_PREP --out-dir $NEW_RB <SEL0> <SEL1>"
  echo "  checks: seed-for-seed split identity vs $ORIG_RB, E_s==30.0, §4 invariants, episode/frame comparison"
  echo "  sidecar: $NEW_RB/dataset_material_provenance.json"
  echo "  samples: $NEW_RB/samples/{kitchen_mesh_seed00000,kitchen_p1_seed01000}_{top_wrist.mp4,top_wrist_w800.gif,orig_vs_new_f0.png}"
  exit 0
fi

[ -f "${SEL0:-}" ] || { echo "STOP: missing kitchen_mesh selection: ${SEL0:-<none>}" >&2; exit 6; }
[ -f "${SEL1:-}" ] || { echo "STOP: missing kitchen_p1 selection: ${SEL1:-<none>}" >&2; exit 6; }
[ ! -e "$NEW_RB/ds_main" ] || { echo "STOP: $NEW_RB/ds_main already exists (never overwrite)" >&2; exit 3; }

# 1. Run existing train_prep_r2.sh (§1-§4 including all §4 invariants) on CPU 12-13
TP_WT="$WT" \
TP_EVAL_SHA="$DEMO_SHA" \
TP_DEMO_SHA7="$DEMO_SHA7" \
TP_RB="$NEW_RB" \
TP_CPU_SET=12-13 \
  bash "$TRAIN_PREP" --out-dir "$NEW_RB" "$SEL0" "$SEL1"

# 2. Verify seed-for-seed split identity vs ORIG_RB, E_s == 30.0, compare episode/frame counts, write provenance sidecar
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  nice -n 19 taskset -c 12-13 \
  "$PY" -I - "$ORIG_RB" "$NEW_RB" "$SEEDS_JSON" "$SEL0" "$SEL1" "$DEMO_SHA" <<'PYEOF'
import hashlib
import json
import re
import sys
from pathlib import Path

orig_rb, new_rb, seeds_p, sel0_p, sel1_p, commit = (
    Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]),
    Path(sys.argv[4]), Path(sys.argv[5]), sys.argv[6],
)


def extract_seeds(list_path: Path):
    out = []
    for ln in list_path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        m = re.search(r"ep_(\d+)\.npz$", ln)
        if not m:
            raise SystemExit(f"STOP: cannot parse seed from {ln}")
        out.append(int(m.group(1)))
    return out


for fname in ("train_list.txt", "holdout_list.txt", "c2_train12_list.txt"):
    os_ = extract_seeds(orig_rb / fname)
    ns_ = extract_seeds(new_rb / fname)
    if os_ != ns_:
        raise SystemExit(f"STOP: {fname} seed split mismatch vs {orig_rb}: orig={len(os_)} new={len(ns_)}")

e_new = json.loads((new_rb / "e.json").read_text(encoding="utf-8"))
if float(e_new.get("E_s", -1)) != 30.0:
    raise SystemExit(f"STOP: new e.json E_s={e_new.get('E_s')!r} != 30.0 (report to teammate)")

ds_compare = {}
for ds_name in ("ds_main", "ds_main_holdout", "ds_c2_train12_smoke"):
    oi = json.loads((orig_rb / ds_name / "dice_base" / "meta" / "info.json").read_text(encoding="utf-8"))
    ni = json.loads((new_rb / ds_name / "dice_base" / "meta" / "info.json").read_text(encoding="utf-8"))
    ds_compare[ds_name] = {
        "orig_episodes": oi["total_episodes"],
        "new_episodes": ni["total_episodes"],
        "orig_frames": oi["total_frames"],
        "new_frames": ni["total_frames"],
        "episodes_equal": oi["total_episodes"] == ni["total_episodes"],
        "frames_equal": oi["total_frames"] == ni["total_frames"],
    }

sidecar = {
    "schema": "elrobot_dataset_material_provenance/v1",
    "commit": commit,
    "worktree": "${REPO}",
    "knife": "v5b_visual",
    "flags": ["--knife-material", "realistic_stainless", "--robot-material", "white_painted"],
    "hand_params": {
        "knife": {
            "blade": {"diffuse_color_constant": [0.86, 0.87, 0.89], "metallic_constant": 1.0, "reflection_roughness_constant": 0.12, "specular_level": 0.5},
            "bolster": {"diffuse_color_constant": [0.78, 0.79, 0.81], "metallic_constant": 1.0, "reflection_roughness_constant": 0.20, "specular_level": 0.5},
            "handle": {"diffuse_color_constant": [0.01, 0.01, 0.01], "metallic_constant": 0.0, "reflection_roughness_constant": 0.52, "specular_level": 0.45},
        },
        "robot": {
            "body": {"diffuse_color_constant": [0.88, 0.88, 0.88], "metallic_constant": 0.0, "reflection_roughness_constant": 0.28, "specular_level": 0.5},
        },
    },
    "seeds_json": str(seeds_p),
    "seeds_json_sha256": hashlib.sha256(seeds_p.read_bytes()).hexdigest(),
    "selections": {
        "kitchen_mesh": {"path": str(sel0_p), "sha256": hashlib.sha256(sel0_p.read_bytes()).hexdigest()},
        "kitchen_p1": {"path": str(sel1_p), "sha256": hashlib.sha256(sel1_p.read_bytes()).hexdigest()},
    },
    "orig_train_main": str(orig_rb),
    "e_json_E_s": e_new["E_s"],
    "e_json_sha256": hashlib.sha256((new_rb / "e.json").read_bytes()).hexdigest(),
    "dataset_comparison": ds_compare,
}
out_p = new_rb / "dataset_material_provenance.json"
out_p.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
print("PROVENANCE_OK:", out_p, json.dumps(ds_compare))
PYEOF

# 3. Export 1 sample per background: no-overlay top+wrist MP4 + 800px GIF + orig-vs-new first-frame PNG
CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  nice -n 19 taskset -c 12-13 \
  "$PY" -I - "$NEW_RB" "$SEEDS_JSON" "$SEL0" "$SEL1" "$FFMPEG" "$FFPROBE" <<'PYEOF'
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

new_rb, seeds_p, sel0_p, sel1_p, ffmpeg, ffprobe = (
    Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5], sys.argv[6],
)
seeds_doc = json.loads(seeds_p.read_text(encoding="utf-8"))
samples_dir = new_rb / "samples"
samples_dir.mkdir(parents=True, exist_ok=True)


def md5_file(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


manifest = {}
for bg, sel_p, sample_seed in (("kitchen_mesh", sel0_p, 0), ("kitchen_p1", sel1_p, 1000)):
    sel = json.loads(sel_p.read_text(encoding="utf-8"))
    new_npz = Path(next(r["npz"] for r in sel["rows"] if r["seed"] == sample_seed))
    orig_npz = Path(seeds_doc["backgrounds"][bg]["seed_to_orig_npz"][str(sample_seed)])
    stem = f"{bg}_seed{sample_seed:05d}"

    with np.load(new_npz) as zn, np.load(orig_npz) as zo:
        nt, nw = np.asarray(zn["images_top"], np.uint8), np.asarray(zn["images_wrist"], np.uint8)
        ot, ow = np.asarray(zo["images_top"], np.uint8), np.asarray(zo["images_wrist"], np.uint8)

    comb_new = np.concatenate([nt, nw], axis=2)  # (N, 224, 528, 3)
    comb_orig_0 = np.concatenate([ot[0], ow[0]], axis=1)  # (224, 528, 3)
    h, w = comb_new.shape[1], comb_new.shape[2]

    # First-frame comparison PNG (orig top, new bottom; zero text overlays)
    cmp_png = samples_dir / f"{stem}_orig_vs_new_f0.png"
    Image.fromarray(np.concatenate([comb_orig_0, comb_new[0]], axis=0)).save(cmp_png)

    mp4_p = samples_dir / f"{stem}_top_wrist.mp4"
    subprocess.run([
        ffmpeg, "-n", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", "10", "-i", "-",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "medium", "-movflags", "+faststart",
        str(mp4_p),
    ], input=comb_new.tobytes(), capture_output=True, check=True)

    gif_p = samples_dir / f"{stem}_top_wrist_w800.gif"
    vf = "fps=10,scale=800:-1:flags=lanczos,split[s0][s1];[s0]palettegen=stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=5"
    subprocess.run([ffmpeg, "-n", "-i", str(mp4_p), "-vf", vf, "-loop", "0", str(gif_p)], capture_output=True, check=True)

    manifest[bg] = {
        "seed": sample_seed,
        "new_npz": str(new_npz),
        "orig_npz": str(orig_npz),
        "n_frames": int(len(comb_new)),
        "mp4": {"path": str(mp4_p), "md5": md5_file(mp4_p), "bytes": mp4_p.stat().st_size},
        "gif": {"path": str(gif_p), "md5": md5_file(gif_p), "bytes": gif_p.stat().st_size},
        "first_frame_compare_png": {"path": str(cmp_png), "md5": md5_file(cmp_png), "bytes": cmp_png.stat().st_size},
        "text_overlay": False,
    }

(samples_dir / "samples_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
print("SAMPLES_OK:", json.dumps(manifest, indent=2))
PYEOF
