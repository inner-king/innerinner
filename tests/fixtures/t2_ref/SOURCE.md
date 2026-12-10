# SOURCE: the reference window of t2_ref_1 (tests/fixtures/t2_ref/t2_ref_1_window.json)

- Original (read only; nothing was written there): /path/to/simfoundry_logs/twoarm/tofu/knife_ratio_research2/runs_b8e7413/t2_ref_1.json
- Whole sha256 of the original: 72a466305b6024378930f1db2fa6b81d395aaddc92b48b317108c35ba5484631 (its first 12: 72a466305b60, the prereg's cite).
- Commit of the reference run (meta.commit): b8e741357adb679c5a941ac498564b0db8836895.
- Copied on 2026-11-15 by coder 1 (V1 judge, prereg 4판 §5): force_N (130 x 3, the steps' force in N, the knife's, before the cap),
  window_steps [47, 94] (1-based, both ends included), window_max_step 84 (1-based), window_max_N, speed_m_s 0.075, meta_times_s.
- Verdict tests read only this copy. The tests check that its median and maximum are 0.12651480020046102 and 1.3044405600019018 (±1e-9),
  and that the original, when it is on this machine, has the same force_N.
