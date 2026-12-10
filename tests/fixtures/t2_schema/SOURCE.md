# SOURCE: T2_RECORD_SCHEMA_ko.md (snapshot for tests/test_elrobot_t2_record_build.py)

- Original: /path/to/simfoundry_logs/twoarm/t2_runner/T2_RECORD_SCHEMA_ko.md (outside the repository; the test does not read it).
- Copied on 2026-11-15 by coder 1 (W6c stage 2), after the §7 additions (r3b_phase, solver block, composite rows expanded), and again with tick_names, the optional joint and board step keys, the particle probe's description, and its four timing keys (3판 follow-up, coder 1).
- Again on 2026-11-15 (coder 1): batch_sha256 is optional in the schema's §1.1 row (a run with no batch, V1, leaves the key out).
- Again on 2026-11-15 (coder 1): finish_timing_s is a row in §1.1 (optional; t2_finish writes it just before the file is written, not build_episode_record; record-only).
- Again on 2026-11-15 (coder 1): board's optional record-only key collider_above_plane_under_live_path_max_mm (the judged 6c value on the recorded blade pose; the judge does not read it).
- Again on 2026-11-15 (coder 1): torque_at_cap's total_steps_at_cap is the chosen joint's count (not any joint, unlike T1), record-only.
- Again on 2026-11-16 (coder 1): q16_step (optional, N x 16, the loop's joints per step) in §7.2; record-only.
- Again on 2026-11-16 (coder 1): coupling_blown_first (optional object: step, solver_t, reason) and solver_warnings (optional list) in §7.1; record-only.
- Again on 2026-11-16 (coder 1, 11판 3h): small_piece_pca_thickness_mm (judged), small_piece_pca_axis_vs_ev_deg (record only) and block_height_mm
  (judged) as optional json keys in §7.1; small_piece_thickness_mm (§1.5) is record only from 11판 3h on.
- sha256 of the copy (T2_RECORD_SCHEMA_ko.md in this folder): a6b8fc1067a0e106c323802ab54599964129c168b28b78faa0b56be365b7a578
- The test reads the copy's tables: §1 (json keys), §2 (npz arrays), §7.1 (json additions), §7.2 (npz additions). To change a key, change the
  schema, copy it here again, and update this hash.

- The research 2 report cited in §2.2 (spike_study_research2/REPORT_ko.md) changed after this copy was first written (its own time stamp
  14:27:21). The hash the schema row gives (57ff429f32faf5ef, first 16 characters) is the file as it is now. The lead's note cited
  7e80a2f408e6 for the report: that is probably the earlier version (not checked).
