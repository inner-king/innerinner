# SOURCE: tests/fixtures/t2_8g (the 8g judge's real-data check; test_elrobot_t2_run_readings.py)

- Copied on 2026-11-16 by coder 1 from /path/to/simfoundry_logs/twoarm/tofu/wallband_research2/fixtures_8g/ (research 2's folder, outside the
  repository; the test does not read it). The .npy files are the same bytes: their sha256 is listed below and was checked after the copy.
- Written by research 2's make_fixtures_8g.py (md5 8be52f2a09ef34b769fdc321de4ae0d6); the definition they use is analyze_8g.py (md5 6cc657f7ef70),
  lines 44–50: the principal axis of the small group's particles (mean-centred, population covariance divided by n), its thickness, and the angle
  to e_v.
- The test computes the expected values from these .npy files only: v1try1 e_v width 28.744848992886986 mm, principal-axis thickness
  22.96909060995584 mm, angle 88.89177226902065 deg; cf_raise8 26.607516161539234, 23.739644347137496, 11.363938929005402.
- Tolerances: the thickness to 1e-9 relative, the angle to 1e-6 deg. A float64 eigendecomposition of a 3×3 matrix over 8280 points agrees across
  LAPACK builds far inside 1e-9; the margins are there for that and for nothing else. The wrong definitions (the largest axis, the angle put
  into the thickness, the sample covariance) are checked against these numbers by the mutation runs, not by the tolerance.

Original notes (fixtures_8g/SOURCE, copied as they are):

# Fixtures for the 8g judge-code tests; written by make_fixtures_8g.py (md5 8be52f2a09ef34b769fdc321de4ae0d6)
# Units: metres, solver frame. Small piece = the group with the fewest particles at step 1896 (np.unique on groups_1896, argmin of counts).
# cutframe_1896 rows are (o, e_u, e_v, e_w); origin = row 0, e_v = row 2.

[v1try1_step1896]
source = /path/to/simfoundry_logs/twoarm/tofu/wallband_research2/replay_snapshots.npz
source_sha256 = 90b77f75a09f3e799bc8f609d47cd939efe71f9f5c748724be9c08e82655d6bc
keys = x_1896, groups_1896, cutframe_1896
groups = {0: 8280, 1: 24840}; small group = 0; n = 8280
v1try1_step1896_small_piece_x_m.npy  shape=(8280, 3) dtype=float64  sha256=e35024b6438b0c3ebc4939de9e711db1fb1026629deb56b3bcc59d71913f8d5d
v1try1_step1896_small_piece_idx.npy  shape=(8280,) dtype=int64  sha256=999433cc623e0904562948c7db251341a29714b4b7813e19844d4314770c5380
v1try1_step1896_e_v.npy  shape=(3,) dtype=float64  sha256=037f9be3cb84d898a48d31637452b7996bf67860a20f00cd3a530b413d81beba
v1try1_step1896_origin_m.npy  shape=(3,) dtype=float64  sha256=9506e35d2f16fe4c6e8262369ff59737d83f7ae95b4e2ce35d03cbd5db85ccda

[cf_raise8_step1896]
source = /path/to/simfoundry_logs/twoarm/tofu/wallband_research2/cf_raise8.npz
source_sha256 = 7e28210170cd199ae97d496513f11b1f49fc1b370e4d86245e405314a9e9bf66
keys = x_1896, groups_1896, cutframe_1896
groups = {0: 8280, 1: 24840}; small group = 0; n = 8280
cf_raise8_step1896_small_piece_x_m.npy  shape=(8280, 3) dtype=float64  sha256=d1ae13d62679a8d55babfd397f1e2238330d8367da921234d3446dd586f123a3
cf_raise8_step1896_small_piece_idx.npy  shape=(8280,) dtype=int64  sha256=999433cc623e0904562948c7db251341a29714b4b7813e19844d4314770c5380
cf_raise8_step1896_e_v.npy  shape=(3,) dtype=float64  sha256=037f9be3cb84d898a48d31637452b7996bf67860a20f00cd3a530b413d81beba
cf_raise8_step1896_origin_m.npy  shape=(3,) dtype=float64  sha256=9506e35d2f16fe4c6e8262369ff59737d83f7ae95b4e2ce35d03cbd5db85ccda
