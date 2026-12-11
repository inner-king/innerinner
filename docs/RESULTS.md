# 실험 결과 목록

실험마다 한 줄입니다. 숫자는 모두 최종 보고서 공개판 r8([FINAL_REPORT_public_ko.md](FINAL_2026-12/FINAL_REPORT_public_ko.md), md5 4c952b8ba21f604bb26c9a9b8956fb6a) 한 곳에서 옮겼고, 그 밖의 숫자는 쓰지 않았습니다. 결과가 나오면 줄을 더합니다.

- 코드, 사전 등록 규칙, 결과 요약: 이 저장소(`integration`).
- 시연 데이터셋(LeRobot): Hugging Face 데이터셋 [hanbin5/innerking-sim-cutting-demos](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos), 실험마다 폴더 하나. 아래 표에는 2026-12-11 08시 기준으로 실제 있는 폴더만 링크했고, 없는 것은 "업로드 예정"으로 적었습니다.
- 학습된 체크포인트(마지막 `pretrained_model`): Hugging Face 모델 [hanbin5/innerking-sim-cutting-policies](https://huggingface.co/hanbin5/innerking-sim-cutting-policies), 실험마다 폴더 하나(같은 방식으로 확인).
- 영상, 평가 기록, 원본 시연, 그림: 팀 Drive(비공개).
- 평가는 모두 시뮬레이션이고, 배경 · 학습 seed 수는 보고서의 각 절에 적혀 있습니다. [사후]는 평가 뒤에 정한 비교로, 미리 정한 판정이 아닙니다.

| 날짜 | 실험 | 결과 (r8) | HF 데이터 폴더 | HF 모델 폴더 | Drive 폴더 |
|---|---|---|---|---|---|
| 2026-12-03 | 두부 깍둑썰기, 옛 손목 카메라, ACT 100k (5.2절) | 학습 배경 **17/40**(A 메시 9/20, P1 8/20; Wilson 95 % 29–58 %), 처음 보는 배경 B **0/20** · D′ **0/20**. 처음 보는 배경에서 안전 위반 B 6판 · D′ 5판 | [tofu_dice_oldwrist_20261203](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/tofu_dice_oldwrist_20261203) | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12-10 | 두부 깍둑썰기, 새 손목 카메라, ACT 100k, 학습 seed 0 (5.3절) | 학습 배경 **22/40**(A 메시 13/20, P1 9/20; Wilson 95 % 40–69 %), B **0/20**, D′ **0/20**. 옛 손목 17/40과 Fisher p 0.37(평가 전에 정함, 차이를 가르지 못함). 안전 접촉 1판(학습 A 메시 시드 917, 이미 자름 미달), 처음 보는 배경 0판 | [tofu_dice_realwrist_20261210](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/tofu_dice_realwrist_20261210) | [2026-12-10_tofu-dice_act_realwrist_seed0_100k](https://huggingface.co/hanbin5/innerking-sim-cutting-policies/tree/main/2026-12-10_tofu-dice_act_realwrist_seed0_100k) | 팀 Drive(비공개) |
| 2026-12-10 | 같은 설정, 학습 seed 1 (5.3절) | 학습 배경 **6/40**(A 메시 2/20, P1 4/20; Wilson 95 % 7–29 %), B **0/20**, D′ **0/20**. seed 0과 Fisher p 0.0003(학습 seed에 따라 결과가 크게 흔들림). 안전 접촉 0판. [사후, 미리 정하지 않음] 두 seed 합 28/80 대 옛 17/40 p 0.43, seed 1만 옛과 p 0.013 | [tofu_dice_realwrist_20261210](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/tofu_dice_realwrist_20261210) | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12-10 | Diffusion Policy, 같은 시연 (5.3절) | 학습 배경 **3/40**(A 메시 2/20, P1 1/20; Wilson 95 % 3–20 %), ACT seed 0과 Fisher p 6.6 × 10⁻⁶(DP가 낮음). B **0/20**, D′ **0/20**. D′에서 안전 접촉 4판(시드 4903 · 4905 · 4912 · 4919; 칼 손잡이와 받침 0 mm, 이미 자름 미달). P1 시드 1919는 시간 초과로 기록이 없어 실패로 셈(n = 40) | [tofu_dice_realwrist_20261210](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/tofu_dice_realwrist_20261210) | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12-10 | SmolVLA, 같은 시연 (5.3절) | 학습 배경 **8/40**(A 메시 6/20, P1 2/20; Wilson 95 % 10–35 %), ACT seed 0과 Fisher p 0.0024(SmolVLA가 낮음). B **2/20**(3–30 %), D′ **0/20**; 20판으로는 ACT와 차이를 가르지 못함(B p 0.49, D′ p 1.0). 안전 접촉 0판 | [tofu_dice_realwrist_20261210](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/tofu_dice_realwrist_20261210) | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12-10 | 오이 물성 상자(stand-in, 30 × 60 × 15 mm) 2번 썰기, ACT 20k (5.4절 (2)) | **7/20**(배경 A 메시 한 곳, 학습 seed 하나, 시뮬; Wilson 95 % 18–57 %). 안전 접촉 0판. 오이 모양이 아닌 상자이므로 "야채 정책"이라고 부르지 않음 | [cucumber_box_standin_20261210](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/cucumber_box_standin_20261210) | [2026-12-10_cucumber-box-standin_act_20k](https://huggingface.co/hanbin5/innerking-sim-cutting-policies/tree/main/2026-12-10_cucumber-box-standin_act_20k) | 팀 Drive(비공개) |
| 2026-12-10 | 복원 채소(오이 재질) v1, 두부 색 겉모습, ACT 20k (5.4절 (3)) | **16/20**(배경 A 메시 한 곳, 학습 seed 하나, 시뮬; Wilson 95 % 58–92 %). 실패 4판은 모두 자름 · 조각 수 미달, 안전 접촉 0판. 오이 상자 7/20과 비교하지 않음 | [cucumber_recon_end60_20261210](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/cucumber_recon_end60_20261210) | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12-11 | 복원 채소(오이 재질) v2, 재료 색 겉모습 (5.4절 (3)) | **12/20**(Wilson 95 % 39–78 %). 실패 8판은 모두 두 번째 자르기를 마치지 못한 2조각, 안전 접촉 0판. [사후, 미리 정하지 않음] v1 16/20 대비 Fisher p 0.301로 차이가 있다고 할 수 없음 | [cucumber_recon_end60_v2_materialcolour_20261211](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/cucumber_recon_end60_v2_materialcolour_20261211) | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12-10 | 런천미트(햄) v1, 두부 색 겉모습, ACT 20k (5.4절 (4)) | **13/20**(배경 A 메시 한 곳, 학습 seed 하나, 시뮬; Wilson 95 % 43–82 %). 실패 7판은 모두 자름 · 조각 수 미달, 안전 접촉 0판 | [luncheon_meat_v1_tofucolour_20261210](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/luncheon_meat_v1_tofucolour_20261210) | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12 | 런천미트(햄) v2, 재료 색 겉모습, 시연 75개 (5.4절 (4)) | **8/20**(Wilson 95 % 22–61 %). 실패 12판은 모두 자름 · 조각 수 미달, 안전 접촉 0판. [사후, 미리 정하지 않음] v1 13/20 대비 Fisher p 0.205로 차이가 있다고 할 수 없음 | 업로드 예정 | 업로드 예정 | 팀 Drive(비공개) |
| 2026-12 | 과제 D: 잘린 음식을 실물처럼 그리기(시제품, 5.7절) | 정책 학습 · 평가에는 쓰지 않음(복원 채소 end60 한 에피소드의 재생 그림만 판정). dense 6/6 · causal 4/4 · Difix 6/6 통과. 껍질 시도(12번, 17개 항목)는 모두 **실패**: 가장 많이 넘은 껍질 fit r3d는 15/17(떨어진 구역 껍질 밝기 22.70 > 22.55, 껍질 얼룩 8.10 > 6.37), 검증 시점 2/2 통과. 껍질 시도는 [사후] 표시 · 한계 문장 그대로 보고서에 있음 | 해당 없음(보고서의 그림 7) | 해당 없음 | 해당 없음 |

모든 줄의 근거 문서: [최종 보고서](FINAL_2026-12/FINAL_REPORT_public_ko.md).

## 최종 보고서 뒤에 더한 실험

아래 숫자는 최종 보고서에 없고, 각 줄의 문서에서 옮겼습니다.

| 날짜 | 실험 | 결과 | HF 데이터 폴더 | 근거 문서 |
|---|---|---|---|---|
| 2026-12-11 | 과제 D 껍질 렌더러(fit r3d)를 다른 야채로, 1단계: 자르기 전 껍질 | 미리 정한 기준으로 **개선 확인**. 학습에 안 쓴 시점의 껍질 ΔE00(dense r1 → fit r3d): carrot 8.26 → 1.36, tofu 22.24 → 3.04, zucchini 47.94 → 13.00, 보호 조건 3개 모두 지킴. dense r1은 약한 기준선이고, 줄어든 폭의 59–77 %는 바닥 규칙에서 옴. 정답은 복원 텍스처(실물 사진 아님) | [veg_recon_multiveg_20261211](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos/tree/main/veg_recon_multiveg_20261211) | [gs_food_multiveg_r1](gs_food_multiveg_r1/README.md) |
| 2026-12-11 | 같은 렌더러, 2단계: MPM으로 자르는 동안(손목 카메라) | carrot **통과**: 단면 T3_mv 중앙값 0.839 → 0.979, 껍질 속 비침 S3_ep 0.296 → 0.034. 칼 궤적 높이 조건으로 tofu · zucchini · red_onion은 빠짐 | 같은 폴더 | 같은 문서 |
| 2026-12-11 | 과제 D 음식 렌더러를 팀원 3DGS 주방(k1207)에: ElRobot이 복원 애호박을 자르는 시연(에피소드 5개, 세 시점) | 시연 영상 · 데이터 생성(판정 실험 아님). 확인: FK로 놓은 칼 = 재생 기록 칼 0.0 mm(130틱), 칼 모델을 시뮬 손목 카메라에 투영해 겹침, 저장소 사본 = 로컬 원본 픽셀 일치. 한계: 로봇이 15 cm 받침 위(실제는 조리대 위), 칼 손목 고정(실제는 쥠), 칼 붙음 끔. 받침을 0.10 m 이하로 낮추면 지금 칼로는 시작 자세가 없음 | 해당 없음(데이터 약 0.4 GB, 미공개) | [gs_food_kitchen_demo_r1](gs_food_kitchen_demo_r1/README.md) |
