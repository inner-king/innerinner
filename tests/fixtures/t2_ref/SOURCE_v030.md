# SOURCE: the reference window of the 30 mm/s reference (tests/fixtures/t2_ref/t2_ref_v030_window.json)

- Original (read only; nothing was written there): /path/to/simfoundry_logs/twoarm/tofu/knife_ratio_research2/runs_b8e7413/t2_ref_v030.json
- Whole sha256 of the original: 78d71b7d22f01b8c558bb90e38dea6dabc8c1a3ab7121825e53d4da82ddbd9d2 (its md5 first 12, the research 2 note: 24074ede15b4).
- Commit of the reference run (meta.commit): b8e741357adb679c5a941ac498564b0db8836895. Prereg: V1_JUDGE_PREREG_ko.md 4.1판, sha256 first 16 08a7c34e94df57e6, §2.
- Copied on 2026-11-15 by coder 1 (V1 judge): force_N (202 x 3, N, the knife's, before the cap), window_steps [47, 166] (1-based, both ends
  included, 120 steps), window_max_step 125 (1-based), window_max_N 1.658163767100044, speed_m_s 0.03, meta_times_s.
- The always-run tests read only this copy: the median over the window is 0.09005843697822757 (±1e-9) and the maximum 1.658163767100044
  (±1e-9). The skippable check reads the original, when it is on this machine, and compares force_N.
