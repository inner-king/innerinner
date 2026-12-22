# 프로젝트 아카이브 (2026-12-22)

프로젝트를 마치며 코드, 데이터, 정책, 실험 기록을 아래 위치에 보관했습니다. 모두 공개입니다.

| 찾는 것 | 위치 |
|---|---|
| 코드, 결과 요약, 공개 보고서 | 이 저장소([RESULTS.md](RESULTS.md), [FINAL_2026-12/](FINAL_2026-12/)) |
| 학습용 시연 데이터(LeRobot 형식) | [innerking-sim-cutting-demos](https://huggingface.co/datasets/hanbin5/innerking-sim-cutting-demos) |
| 학습한 정책 체크포인트 | [innerking-sim-cutting-policies](https://huggingface.co/hanbin5/innerking-sim-cutting-policies) |
| 실험 원본 기록(시연·평가 npz와 json, 로그, 학습 출력, 분석 스크립트, 작업 문서) | [innerking-experiment-records](https://huggingface.co/datasets/hanbin5/innerking-experiment-records) |
| 정리 전 전체 git 이력(로컬 브랜치와 태그) | 같은 기록 저장소의 `code/innerinner_all_refs_20261222.bundle` |

다섯 채소 공동 학습 자료는 데이터 저장소의 `veg5_pooled_20261219/`와 정책 저장소의 `2026-12-19_veg5-pooled_diffusion_35k/`, `2026-12-20_veg5-pooled_smolvla_30k/`에 있습니다.

## 실험 기록에서 파일 찾기

- `index/plan.tsv.zst`: 작업 폴더의 모든 파일이 어느 묶음에 들어갔는지, 빠졌다면 왜 빠졌는지 적은 목록입니다.
- `manifests/`: 묶음마다 파일별 크기와 sha256을 적은 목록입니다.
- `shards/`: 파일을 담은 `tar.zst` 묶음입니다.

처음 읽는다면 `simfoundry_logs__PROJECT_RECORD_2026-12-17` 묶음의 프로젝트 기록부터 보기를 권합니다.

## 빠지거나 바뀐 것

- 텍스트 파일의 서버 주소, 개인 메일, 키는 `<ip>`, `<mac>`, `<mail>`, `<key>`로 바꾸었습니다.
- YouTube 영상에서 나온 프레임과 영상, 논문 파일, 팀원 개인 Drive의 사본, 다시 설치할 수 있는 환경은 넣지 않았습니다.
- 실행 스크립트는 당시 경로를 그대로 담고 있어 다른 컴퓨터에서는 경로를 고쳐야 합니다.
- 작업 문서에는 나중에 정정된 내용이 있습니다. 최종 수치는 [RESULTS.md](RESULTS.md)를 따릅니다.
