#!/bin/zsh
# [ours] 실제 녹화(12-08 두부 썰기)에서 썰기 전 칼 보정(1부 구간 0–27)과 로봇이 멈춘 시간을 빼고 파트별 배속으로:
#   real_segments.json (관절 속도 > 1°/s, 앞뒤 0.3 s, 2 s 안 쉼은 합침)
set -e
cd "$(dirname "$0")"
SC=${REAL_SCEN:-../../arm_viewer/synth/scenarios}   # 실제 녹화(탑 · 손목 mp4) 폴더, reports/93_gs_synth/real/
# 배속 = 합성 칼 하강 속도 12.9 mm/s ÷ 실제 칼 하강 속도 (칼날 최저점 FK, 0.5 s 창, 내려가는 중 중앙값)
#   1부 2.22 mm/s → 5.8배, 2부 3.26 mm/s → 4.0배  (두부를 가르는 칼 속도가 네 화면에서 같게)
for part in tofu9_real_20261208 tofu9_real_20261208_part2; do
  [ $part = tofu9_real_20261208 ] && SPD=5.8 || SPD=4.0
  expr=$(python3 -c "import json;print('+'.join(f'between(t,{a},{b})' for a,b in json.load(open('real_segments.json'))['$part']))")
  # 새 시각 = 이 시각까지 남긴 구간 길이의 합 / 배속 (프레임 번호가 아니라 원래 시각 기준 → 탑 · 손목이 같은 시간축)
  kept=$(python3 -c "import json;print('+'.join(f'clip(T-{a},0,{round(b-a,2)})' for a,b in json.load(open('real_segments.json'))['$part']))")
  for cam in top wrist; do
    ffmpeg -v error -y -i $SC/$part/$cam.mp4 -an -vf "select='$expr',setpts='($kept)/$SPD/TB',fps=25,scale=960:540" \
      -c:v h264_videotoolbox -b:v 4M -pix_fmt yuv420p _${part}_$cam.mp4 &
  done
done
wait
for cam in top wrist; do
  printf "file '_tofu9_real_20261208_%s.mp4'\nfile '_tofu9_real_20261208_part2_%s.mp4'\n" $cam $cam > _list_$cam.txt
  ffmpeg -v error -y -f concat -safe 0 -i _list_$cam.txt -c copy -movflags +faststart real_$cam.mp4
done
rm -f _tofu9_* _list_*
ls -la real_*.mp4
