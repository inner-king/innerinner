# 다른 야채 r1의 당근 무늬 확인 (12-11 12:1x)

- 그림: `carrot_pattern_chain.png` (md5 fdb2037277c177af9369fc8d1b6ed686). 왼쪽부터:
  1. 원본 영상 프레임(s3_ground/raw_img.png, 448×252를 키움)의 같은 자리
  2. 단계 5가 22번째로 물체를 빼기 직전의 작업 그림(detected_phrases/iter_22.png)
  3. 단계 5가 잘라 낸 물체 그림(masked_object/iter_22.png)
  4. Hunyuan 메시(s8_pose/front_views/iter_22/view_D_az135.png)
- 자산: yt_carrot_AqheTkH9Bjc_r1 iter_22, model ohivzu. 고른 규칙(selection_mv_r1.json)에서 Q1–Q4를 통과한 당근 중 부피가 가장 커서 뽑혔어요.
- 원인:
  - 원본 영상에는 무늬가 없어요. 이 자리에는 평범한 당근 썬 조각 더미가 있어요.
  - 단계 5는 물체를 하나씩 지우고 그 자리를 그림 모델(Qwen-Image-2.1-Turbo, 설정은 gemini-3-pro-image)로 다시 칠해요. 21번 지운 뒤 이 자리에는 흐릿한 당근 흔적만 남았어요.
  - 그 흔적이 22번째 "carrot"으로 잡혔고, 잘라 낸 물체 그림에 소용돌이 무늬가 이미 있어요.
  - Hunyuan이 그 무늬를 텍스처와 표면 요철(그림 4) 모두로 옮겼어요.
- 정확히 어느 단계에서 무늬가 생겼는지는 못 정했어요. 단계 6 업샘플 그림(s6_upsample/upsampled/iter_22_transparent.png)이 지워졌어요.
- 영향: r1 숫자는 복원 텍스처를 정답으로 재요. 그래서 이 무늬를 잘 옮길수록 점수가 좋아요. 당근 결과는 "당근을 잘 그린다"가 아니라 "이 자산을 잘 옮긴다"는 뜻이에요.
- 통째 당근(iter_26 kfiinn, iter_28 kvtplm)은 파이프라인 크기 검사 경고(Q2) 때문에 빠졌어요.
