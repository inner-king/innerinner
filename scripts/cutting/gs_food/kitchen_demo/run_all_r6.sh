#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
# Render episodes 0-4 of the v2 s0 run on the k1207 kitchen (demo_k1207_r6.py, CPU), package them as a small
# dataset (package_r5.py) and encode one video per episode plus one for all five.
#
# usage: SIMFOUNDRY_LOGS=<data root> run_all_r6.sh OUT_DIR
# env:   PY (python, default: python), FF (ffmpeg, default: ffmpeg), CPUS (taskset list, default: none)
set -u
OUT=${1:?OUT_DIR}
: "${SIMFOUNDRY_LOGS:?set SIMFOUNDRY_LOGS}"
HERE=$(cd "$(dirname "$0")" && pwd)
PR=$SIMFOUNDRY_LOGS/render_gs_food_2026-12/proto_r1
PY=${PY:-python}; FF=${FF:-ffmpeg}
TS=(); [ -n "${CPUS:-}" ] && TS=(taskset -c "$CPUS")
mkdir -p "$OUT/dataset"
cd "$PR" || exit 1     # render_r1 reads some inputs relative to the prototype folder
for k in 0 1 2 3 4; do
  out=$OUT/dataset/episode_0000$k; mkdir -p "$out"
  CUDA_VISIBLE_DEVICES= nice -n 19 "${TS[@]}" "$PY" -I "$HERE/demo_k1207_r6.py" --ep $k --out "$out" > "$OUT/render_e$k.log" 2>&1
  rc=$?; echo "EP $k render rc $rc"; [ $rc -ne 0 ] && { tail -5 "$OUT/render_e$k.log"; exit 1; }
done
"$PY" -I "$HERE/package_r5.py" "$OUT/dataset" "$PR" 0 1 2 3 4 || exit 1
cd "$OUT/dataset" || exit 1
for k in 0 1 2 3 4; do
  "$FF" -y -loglevel error -framerate 10 -i episode_0000$k/video_frames/f%03d.png -c:v libx264 -crf 18 -pix_fmt yuv420p \
    -movflags +faststart episode_0000$k/episode_0000$k.mp4 || exit 1
  echo "file 'episode_0000$k/episode_0000$k.mp4'"
done > concat.txt
"$FF" -y -loglevel error -f concat -safe 0 -i concat.txt -c copy ../demo_k1207_zucchini_elrobot_ep0-4.mp4 || exit 1
cd "$OUT" || exit 1
"$FF" -y -loglevel error -i demo_k1207_zucchini_elrobot_ep0-4.mp4 \
  -vf "fps=5,scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];[b][p]paletteuse=dither=bayer" \
  demo_k1207_zucchini_elrobot_ep0-4_800px.gif || exit 1
echo ALL DONE
