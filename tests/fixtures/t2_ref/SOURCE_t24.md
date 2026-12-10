# SOURCE: the 24 mm reference windows (t2_ref_t24_v075_window.json, t2_ref_t24_v030_window.json; the 4.2판 reference)

- Originals (read only): /path/to/simfoundry_logs/twoarm/tofu/knife_ratio_research2/runs_b8e7413/t2_ref_t24_v075.json (sha256 fa96fa58…)
  and t2_ref_t24_v030.json (sha256 b02f1fc5…). Each copy's source_sha256 is the whole hash of its original.
- Copied on 2026-11-15 by coder 1: force_N (the knife's, N, before the cap), window_steps (1-based, both ends in), window_max_step (1-based),
  window_max_N, speed_m_s, meta_plane_y_m (0.1223 m: the solver plane the reference ran on), meta_commit.
- The verdict's references are these two files. Their medians (reference_from_result): 0.08781954036545278 (0.075 m/s, window 47..94) and
  0.04858222729467517 (0.03 m/s, window 47..166).
- The 22 mm references (t2_ref_1_window.json, t2_ref_v030_window.json) stay as the second case, record-only (REFERENCE_PINS_T22_RECORD).
