# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the knife mount (scripts/elrobot/twoarm/knife_mount.py, coder 2, 2026-11-14; review K0): the file's rotation is not
orthonormal and the loaded one is; the loaded rotation is scipy's Rot.from_matrix of the file to 1e-9; the translation is unchanged;
a reflection is refused; the records hash the file and the matrix; and the clearance archive's knife points match the orthonormal
mount and not the raw one. The file-based checks are skipped when the file is not on this machine."""

import hashlib, os
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

_spec = importlib.util.spec_from_file_location(
    "knife_mount", Path(__file__).resolve().parents[1] / "scripts" / "elrobot" / "twoarm" / "knife_mount.py")
km = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(km)

REAL_FILE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/elrobot_test1/twoarm/knife_frame_nograv.json'))
ARCHIVE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/layout/clearance_points.npz'))
REAL_SHA = "74e99aebf634be04cf6790d3a89348c3e3c7e372b61d3ccb37da65de9c694721"
needs_real_file = pytest.mark.skipif(not REAL_FILE.exists(), reason="the knife mount file is not on this machine")
needs_archive = pytest.mark.skipif(not (REAL_FILE.exists() and ARCHIVE.exists()),
                                   reason="the knife mount file or the clearance archive is not on this machine")


def _write_mount(tmp_path, T):
    path = tmp_path / "mount.json"
    path.write_text(json.dumps({"T_G_knife": T.tolist()}), encoding="utf-8")
    return path


def _non_orthonormal():
    """A mount with the file's kind of error: a 0.9994 stretch in the blade's z and a 0.0239 skew between columns 0 and 1."""
    T = np.eye(4)
    skew = np.array([[1.0, 0.0239, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    T[:3, :3] = Rot.from_euler("xyz", [10.0, 20.0, 30.0], degrees=True).as_matrix() @ np.diag([1.0, 1.0, 0.9994]) @ skew
    T[:3, 3] = [0.1, -0.05, 0.12]
    return T


def test_the_file_rotation_fails_the_orthonormal_check():
    raw = _non_orthonormal()[:3, :3]
    assert not km.is_orthonormal(raw)
    assert km.orthogonality(raw)[1] > km.ORTHO_TOL


@needs_real_file
def test_the_real_file_fails_the_check_and_its_loaded_rotation_passes():
    raw = np.array(json.loads(REAL_FILE.read_text(encoding="utf-8"))["T_G_knife"], dtype=float)[:3, :3]
    assert not km.is_orthonormal(raw)
    assert km.is_orthonormal(km.load_knife_mount(str(REAL_FILE))["T"][:3, :3])


def test_the_loaded_rotation_is_orthonormal(tmp_path):
    result = km.load_knife_mount(str(_write_mount(tmp_path, _non_orthonormal())))
    assert km.is_orthonormal(result["T"][:3, :3])


def test_the_loaded_rotation_is_scipys_from_matrix_of_the_file_to_1e9(tmp_path):
    raw = _non_orthonormal()
    result = km.load_knife_mount(str(_write_mount(tmp_path, raw)))
    assert np.max(np.abs(result["T"][:3, :3] - Rot.from_matrix(raw[:3, :3]).as_matrix())) < 1e-9


def test_the_translation_is_unchanged_and_the_bottom_row_is_kept(tmp_path):
    raw = _non_orthonormal()
    result = km.load_knife_mount(str(_write_mount(tmp_path, raw)))
    assert np.array_equal(result["T"][:3, 3], raw[:3, 3])
    assert np.array_equal(result["T"][3], [0.0, 0.0, 0.0, 1.0])


def test_a_reflection_is_refused(tmp_path):
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, 1.0, -1.0])
    with pytest.raises(ValueError):
        km.load_knife_mount(str(_write_mount(tmp_path, T)))


def test_the_record_hashes_the_file_and_the_matrix(tmp_path):
    path = _write_mount(tmp_path, _non_orthonormal())
    result = km.load_knife_mount(str(path))
    assert result["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert result["T_sha256"] == km.matrix_sha256(result["T"])
    rec = km.record(result)
    assert set(rec) == {"file_sha256", "T_sha256", "raw_det", "raw_rtr_offdiag_max", "correction_deg", "moved_mm_at_blade_tip",
                        "moved_mm_at_edge_mid"}
    assert all(isinstance(v, (str, float)) for v in rec.values())


@needs_real_file
def test_the_real_file_has_the_recorded_hash_and_the_measured_error():
    result = km.load_knife_mount(str(REAL_FILE))
    assert result["file_sha256"] == REAL_SHA
    assert result["raw_det"] == pytest.approx(0.9994297942255046, rel=1e-9)
    assert result["raw_rtr_offdiag_max"] == pytest.approx(0.023878981856333803, rel=1e-9)


@needs_archive
@pytest.mark.parametrize("density", ["dense", "coarse"])
def test_the_archive_knife_points_match_the_orthonormal_mount_and_not_the_raw_one(density):
    T = km.load_knife_mount(str(REAL_FILE))["T"]
    raw = np.array(json.loads(REAL_FILE.read_text(encoding="utf-8"))["T_G_knife"], dtype=float)
    z = np.load(ARCHIVE, allow_pickle=False)
    kf, g = z[f"{density}__knife_kframe"], z[f"{density}__knife"]
    pts = (T[:3, :3] @ kf.T).T + T[:3, 3]
    assert np.max(np.linalg.norm(pts - g, axis=1)) * 1000.0 < 1e-3
    pts_raw = (raw[:3, :3] @ kf.T).T + raw[:3, 3]
    assert np.max(np.linalg.norm(pts_raw - g, axis=1)) * 1000.0 > 1e-3  # the archive was built with the orthonormal mount
