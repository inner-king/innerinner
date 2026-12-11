# 과제 D 다른 야채로 넓히기 r1 — 덧붙임 1 (결과 전에 잠금)

> 공개판입니다. 원본(md5 d648101f385dfc379712b098c50d7b33)에서 서버 · 세션 이름만 바꿨고, 숫자와 판정은 원본 그대로입니다. 이 기록의 "복원 채소(파일 라벨 cucumber)" · "지금 애호박"은 복원 애호박(기록 이름 cucumber, 오이 재질로 시뮬)입니다(LiDAR 부엌 iter_3).


작성: 과제 D, 2026-12-11 09:3x KST. 본 기준 GATES_multiveg_skin_r1_ko.md(c8a7765b)는 그대로예요. 야채 고르기(selection_mv_r1.json 40fe9579)만 끝났고, 조각 · 렌더 · 학습은 아직 하나도 안 했어요.

## 고르기 결과 (본 규칙)
- 통과 3종: carrot(yt_carrot_AqheTkH9Bjc_r1 iter_22), tofu(yt_tofu_3RJpRrW1_-M_t10p5_r1 iter_4, white_tofu_block), zucchini(yt_zucchini_mBRy2DZCz_o_t10p5_v4sup_r1 iter_2).
- n = 3이라 성공 (1)은 3종 모두에서 E가 줄어야 해요(80 % 올림).
- cucumber 7개, onion 2개 후보는 모두 Q2(파이프라인 크기 검사 경고 footprint 또는 height)에서 빠졌어요.

## 덧붙이는 것: 보조 묶음 (성공 판정에 안 넣음)
- 본 규칙으로 하나도 안 남은 종류(cucumber, onion)는 Q2만 빼고 Q1 · Q3 · Q4를 통과한 것 중 부피가 가장 큰 것을 하나씩 같이 돌려요.
  - cucumber: yt_cucumber_6H-0zH5D2tk_r1 iter_0(경고 footprint)
  - onion: yt_onion_gvaenBbzkwk_t4p5_r1 iter_0(red_onion, 경고 height)
- 만드는 법 · 숫자 · 보호 조건은 본 기준과 똑같아요. 결과는 "보조, 크기 검사 경고 있음"으로 따로 적고, 성공 (1) · (2)의 개수에는 넣지 않아요.
- 이유: 사용자 요청이 "다른 야채로 확장"이라 종류를 넓혀 보는 값이 있어요. 다만 크기 경고가 있는 복원은 조각 크기와 화소 크기가 실제와 다를 수 있어 판정에서는 빼요.
