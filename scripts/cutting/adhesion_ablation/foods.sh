#!/bin/bash
# 11-24 reports/65 칼 힘 한계: 공통 설정과 식재료별 인자(reports/61 phys.sh·runs/*/cmd.txt 와 같음, 이어 하기 --plan2 는 뺌 — 첫 칼질만 봄).
# source 해서 씀. 첫 칼질 끝(top0 마지막 줄 + 1)까지만 = MAXS(reports/61 log.npz 에서 읽은 값).
COMMON="--no_og --dx 0.00167 --side_margin 0.045 --knife_height 0.05 --knife_side --blade_split \
 --adhesion film3 --adh_release none --bounce_damp 2000 --top_s 0.6 --gap_contact 1.0 --face_tan --knife_bevel 0.045 --release_outer --reside \
 --pinch_extra 0.0035 --end_damp 50000 --spine_topple 3 \
 --knife_friction_post 0.1 --adh_anchor --adh_anchor_hi 0.001 --kerf_slip --kerf_depth 30 --adh_tau 30"
PLANF="--plan 3,3,3,3 --hold_follow 0.009 --rest_s 0.5 --lift 0 --lift_clear 0.015"
declare -A FOOD MAXS OVL
FOOD[cucumber]="--shape Data/food/shapes/cucumber_k40t --wet 0.837 $PLANF";                                   MAXS[cucumber]=2616
FOOD[carrot]="--shape Data/food/shapes/carrot_k40t --wet 0.837 $PLANF";                                       MAXS[carrot]=2485
FOOD[zucchini]="--shape Data/food/shapes/zucchini_k40t --wet 1.004 --Gc 125 $PLANF --side_margin 0.050";      MAXS[zucchini]=2832
FOOD[potato]="--shape Data/food/shapes/potato_k30t --wet 1.256 --top_margin 0.11 $PLANF --side_margin 0.058"; MAXS[potato]=3045
FOOD[garlic]="--shape Data/food/shapes/garlic_clove --wet 1.256 $PLANF";                                      MAXS[garlic]=2116
FOOD[onion]="--shape Data/food/shapes/onion_half --no_layers --wet 0.5 --top_margin 0.12 $PLANF";             MAXS[onion]=2566
FOOD[green_onion]="--shape Data/food/shapes/green_onion_v3 --dx 0.00125 --region_E_mul 0.4 --region_xmin 0.016 --wet 0.837 \
 --plan 3,3,3,3,3,3 --hold_follow 0.009 --rest_s 0.5 --lift 0 --lift_clear 0.015";                            MAXS[green_onion]=2366
for f in cucumber carrot zucchini potato garlic onion; do OVL[$f]=${SIMFOUNDRY_OVERLAY:-}; done   # 물리만 보는 --no_og 판의 솔버 복사본(로봇 에피소드에는 안 씀)
OVL[green_onion]=${SIMFOUNDRY_OVERLAY7:-}   # 겉 띠 탄성 배율(--region_E_mul)이 든 복사본(reports/61 과 같음)
# 밀며 썰기: ξ(명목) = 2π·진폭·빈도 ÷ 내려가는 빠르기(40 mm/s). 빈도 1.5 Hz → ξ 1 = 4.244 mm, ξ 1.5 = 6.366 mm
SAW1="--saw_amp 0.004244 --saw_hz 1.5"
SAW15="--saw_amp 0.006366 --saw_hz 1.5"
PYB=${PYB:-python}   # simfoundry 환경(Isaac Sim 5.1 + OmniGibson)의 python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
