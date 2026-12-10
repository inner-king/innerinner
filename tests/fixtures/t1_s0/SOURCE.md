# SOURCE: T1 episode s0, overlapping keys only (tests/fixtures/t1_s0/overlap.json)

- Original folder (read only; nothing was written there): /path/to/simfoundry_logs/twoarm/tofu_episodes/T1_v2_batch20/s0/
- Files read: episode.json (sha256 a9a9e87dc53a03cd4f7eb7bf660f529594da30af3448efa33e3de5a50e1e3443), episode.npz (sha256 548a7f2fdf9877ea25826bc3b29965253137a8d70d350a7ccddbd076c2a81ad2); the npz was hashed, not
  read: its arrays do not carry an overlapping key with the same meaning (T2_RUN_STATE_ko.md §5).
- Extracted on 2026-11-15 by coder 1 (W6c stage 2): the keys seed, layout_sha256, stopped, stop_source, phases_run, arm_collision, ticks, record_errors, camera_frames, joint_limit, knife_mount_drift, bolster.
- The adapter in tests/test_elrobot_t2_record_t1_overlap.py maps these values to a RunState. The test checks that the record gives the
  same values for the keys whose meaning is the same (T2_RUN_STATE_ko.md §5: "같음" and "부분"). It skips when the folder is absent; when
  the folder is present and its files no longer hash to the values above, the test fails (the fixture is not the original any more).
