# 참고자료

**쓴 곳**: 이 모듈에서 실제로 쓴 자리. 「시도」 = 해 봤지만 채택 안 함(수치는 EXPERIMENTS.md). 「관련」 = 같은 문제를 다룬 연구로 비교 · 배경용.

## 가우시안 스플래팅

| 자료 | 쓴 곳 |
|---|---|
| Kerbl, Kopanas, Leimkühler, Drettakis. *3D Gaussian Splatting for Real-Time Radiance Field Rendering.* ACM TOG (SIGGRAPH) 2023. [arXiv:2308.04079](https://arxiv.org/abs/2308.04079) | `gs_train.py` 기본 손실(0.8 L1 + 0.2 D-SSIM) · 밀도 조절 · SH |
| Ye et al. *gsplat: An Open-Source Library for Gaussian Splatting.* 2024. [arXiv:2409.06765](https://arxiv.org/abs/2409.06765), [github.com/nerfstudio-project/gsplat](https://github.com/nerfstudio-project/gsplat) | 모든 CUDA 래스터화(1.5.3) |
| Yu, Chen, Huang, Sattler, Geiger. *Mip-Splatting: Alias-free 3D Gaussian Splatting.* CVPR 2024. [arXiv:2311.16493](https://arxiv.org/abs/2311.16493) | `gs_train.py --aa`(2D 필터) |
| Ye et al. *AbsGS: Recovering Fine Details for 3D Gaussian Splatting.* ACM MM 2024. [arXiv:2404.10484](https://arxiv.org/abs/2404.10484) | `--absgrad` |
| Kheradmand et al. *3D Gaussian Splatting as Markov Chain Monte Carlo.* NeurIPS 2024. [arXiv:2404.09591](https://arxiv.org/abs/2404.09591) | `--mcmc` |
| Huang, Yu, Chen, Geiger, Gao. *2D Gaussian Splatting for Geometrically Accurate Radiance Fields.* SIGGRAPH 2024. [arXiv:2403.17888](https://arxiv.org/abs/2403.17888) | `--normal-w`(법선 손실) — 시도 |
| Hamdi et al. *GES: Generalized Exponential Splatting for Efficient Radiance Field Rendering.* CVPR 2024. [arXiv:2402.10128](https://arxiv.org/abs/2402.10128) | 경계 커널 `--sharp` — 시도 |
| Liu et al. *Deformable Beta Splatting.* SIGGRAPH 2025. | 경계 커널 — 시도(같은 계열) |
| Wu et al. *Difix3D+: Improving 3D Reconstructions with Single-Step Diffusion Models.* CVPR 2025. [arXiv:2503.01774](https://arxiv.org/abs/2503.01774) | `experiments/difix_*.py` — 시도 |
| Yang et al. *Depth Anything V2.* NeurIPS 2024. [arXiv:2406.09414](https://arxiv.org/abs/2406.09414) | 단안 깊이 사전 — 시도 |
| Spark (World Labs), three.js 가우시안 렌더러. [github.com/sparkjsdev/spark](https://github.com/sparkjsdev/spark) | 콘솔 뷰어(이 모듈 밖) · 평탄 커널 식 출처 |
| Elluswamy (Tesla). X 게시물: FSD 의 생성형 가우시안 스플래팅(약 220 ms, 초기화 없음, 동적). | 이 작업의 출발점(「GS 먼저, 디퓨전 나중」) — 관련 |

## 자세 · 카메라 · 표면

| 자료 | 쓴 곳 |
|---|---|
| Schönberger, Frahm. *Structure-from-Motion Revisited.* CVPR 2016. [COLMAP](https://colmap.github.io/), pycolmap 4.2 | `arkit_sfm.py`, `sfm_video.py` |
| Umeyama. *Least-squares estimation of transformation parameters between two point patterns.* IEEE TPAMI 13(4), 1991. | SfM → ARKit 좌표 닮음 변환 |
| Apple ARKit 문서 (`ARFrame.camera`: intrinsics, transform), LiDAR `sceneDepth`. [developer.apple.com/documentation/arkit](https://developer.apple.com/documentation/arkit) | 스캔 입력의 K · 자세 · 깊이 |
| Kannala, Brandt. *A Generic Camera Model and Calibration Method for Conventional, Wide-Angle, and Fish-Eye Lenses.* IEEE TPAMI 28(8), 2006. | 탑 카메라 fisheye 모델 · OpenCV `fisheye` |
| OpenCV camera calibration / fisheye 문서. [docs.opencv.org](https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html) | 렌즈 왜곡 펴기 · 맞추기 |
| Curless, Levoy. *A Volumetric Method for Building Complex Models from Range Images.* SIGGRAPH 1996. | `experiments/gs_tsdf.py`(TSDF) — 시도 |
| Lorensen, Cline. *Marching Cubes.* SIGGRAPH 1987. | `vworld/world.py tofu_surface`, `gs_surface_proxy.py` |

## MPM · 절단

| 자료 | 쓴 곳 |
|---|---|
| Sulsky, Chen, Schreyer. *A Particle Method for History-Dependent Materials.* CMAME 118, 1994. | MPM 원형 |
| Stomakhin et al. *A Material Point Method for Snow Simulation.* SIGGRAPH 2013. | 그래픽스 MPM(탄소성) 배경 |
| Hu et al. *A Moving Least Squares Material Point Method with Displacement Discontinuity and Two-Way Rigid Body Coupling.* ACM TOG (SIGGRAPH) 2018. | innerinner `simfoundry/cutting/mpm.py`(MLS-MPM, 칼 양쪽 격자 장 = CPIC 계열) [innerinner] |
| Wolper et al. *CD-MPM: Continuum Damage Material Point Methods for Dynamic Fracture Animation.* SIGGRAPH 2019. | 균열 · 파괴 에너지(G_c) — 관련 |
| Griffith. *The Phenomena of Rupture and Flow in Solids.* Phil. Trans. R. Soc. A 221, 1921. | 에너지 균형 균열 기준 |
| Xie et al. *PhysGaussian: Physics-Integrated 3D Gaussians for Generative Dynamics.* CVPR 2024. [arXiv:2311.12198](https://arxiv.org/abs/2311.12198) | MPM 입자 = 가우시안, 공분산 F Σ Fᵀ (`dataset/tofu_cut_gs.py` 와 같은 생각) — 관련 |
| NVIDIA Warp. [github.com/NVIDIA/warp](https://github.com/NVIDIA/warp) (1.19) | innerinner MPM 커널, `warp_fastlaunch.py` |
| Hu et al. *Taichi: A Language for High-Performance Computation on Spatially Sparse Data Structures.* SIGGRAPH Asia 2019. | `vworld/mpm_tofu.py`(12-07 라벨 생성기) |
| Genesis. [github.com/Genesis-Embodied-AI/Genesis](https://github.com/Genesis-Embodied-AI/Genesis) | MPM 절단 — 시도(칼에 6~17 cm 밀림) |

## 렌더 · 데이터셋 · 정책

| 자료 | 쓴 곳 |
|---|---|
| Blender Cycles (5.2 LTS). [docs.blender.org/manual/en/latest/render/cycles](https://docs.blender.org/manual/en/latest/render/cycles/index.html) | `scen_render_blender.py`: 경로 추적, 그림자 받이(shadow catcher), Points to Volume → Volume to Mesh |
| Debevec. *Rendering Synthetic Objects into Real Scenes.* SIGGRAPH 1998. | 실제(가우시안) 배경 + 환경 빛 + 그림자 받이 합성 방식 |
| SimFoundry (innerinner 상류). `README_upstream.md` | 오브젝트 · 장면 파이프라인, 비교 기준(논문 그림 표 2) |
| Hunyuan3D 2.1 (Tencent, 2025), SAM 3 (Meta, 2025) | 논문 그림 (c) 오브젝트 메쉬 · 자르기(이 모듈 밖) |
| Shukor et al. *SmolVLA: A Vision-Language-Action Model for Affordable and Efficient Robotics.* 2025. [arXiv:2506.01844](https://arxiv.org/abs/2506.01844) | 합성 시연으로 학습할 정책(innerinner `tofu_warp/vla`) |
| LeRobot. [github.com/huggingface/lerobot](https://github.com/huggingface/lerobot) | 데이터셋 형식(`tofu_gs/to_lerobot.py`, innerinner) |

## 팀 안 문서

- `docs/FOOD_CUTTING_PROGRESS_ko.md` 13~16 절: ElRobot 두부 Warp MPM(w2), 3×3 깍둑썰기, 감자 · 돼지고기, 부엌 다시 그리기.
- `scripts/cutting/tofu_warp/README.md`: `WarpTofu`, 칼 접착 수정, 닫힌 고리 평가.
- `scripts/cutting/food/README.md`: `food_variation.py`(두부 E 26.4 kPa CV 10 %, G_c 3 J/m² CV 15 %, 80 × 50 × 30 mm).
- `scripts/cutting/kitchen/README.md`: 팀원 LiDAR 부엌에 키네마틱 ElRobot 다시 그리기(12-10).
- `figures/paper_fig/index.html`: 이 모듈 결과로 만든 논문 그림 · 표(한/영).
