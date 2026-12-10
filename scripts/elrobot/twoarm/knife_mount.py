# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The wrist knife's mount transform, made orthonormal (coder 2, 2026-11-14; review K0). Pure: numpy and scipy only.

knife_frame_nograv.json holds the knife's mount T_G_knife, whose rotation part is not orthonormal: det 0.99943 and the dot product of
columns 0 and 1 is −0.0239. The simulator's own result does not change, because scipy's Rot.from_matrix returns the nearest rotation
of its input (the polar factor, to about 1e-15), and the fixed joint and the knife pose are set through it. The runner's products with
the raw matrix (cut_world, the camera aim) were wrong by that difference: 1.91 mm at the blade tip. clearance_points.npz was built with
the orthonormal mount (its knife points match it to 0.0000 mm), so the runner and the clearance check now use the same knife.

load_knife_mount returns the nearest rotation, with the translation unchanged, and refuses an input that is no rotation to begin with
and any result that is not orthonormal.
"""

import hashlib
import json

import numpy as np

ORTHO_TOL = 1e-6  # |det − 1| and max |RᵀR − I| must both be below this
BLADE_TIP_X_M = 0.16  # the knife frame's x at the blade tip (the blade is 0.16 m long)
EDGE_MID_X_M = 0.050  # the runner's KNIFE_EDGE_X: the point cut_world multiplies by T_G_KNIFE


def orthogonality(R):
    """The determinant of a 3×3 matrix and the largest entry of |RᵀR − I|.

    Args:
        R (array-like): a 3×3 matrix.

    Returns:
        A tuple (det, deviation).
    """
    R = np.asarray(R, dtype=float)
    return float(np.linalg.det(R)), float(np.max(np.abs(R.T @ R - np.eye(3))))


def is_orthonormal(R, tol=ORTHO_TOL):
    """Whether a 3×3 matrix is a rotation to within tol: |det − 1| and max |RᵀR − I| both below it."""
    det, deviation = orthogonality(R)
    return abs(det - 1.0) < tol and deviation < tol


def nearest_rotation(R):
    """The rotation nearest to R in the Frobenius norm (the polar factor, by SVD), with determinant +1.

    Args:
        R (array-like): a 3×3 matrix.

    Returns:
        A 3×3 rotation matrix.
    """
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    sign = np.sign(np.linalg.det(U @ Vt))
    return U @ np.diag([1.0, 1.0, sign]) @ Vt


def matrix_sha256(T):
    """The SHA-256 of a float64 array's little-endian bytes: the record of an orthonormal matrix in the json."""
    return hashlib.sha256(np.ascontiguousarray(T, dtype="<f8").tobytes()).hexdigest()


def _trace_angle_deg(A):
    """The angle whose cosine is (trace(A) − 1)/2: the rotation angle that the trace formula gives for A, in degrees.

    The correction from the raw rotation to the nearest one is a stretch rather than a turn, so this is a size, not an axis. It is
    about 1° for the file's mount, well above the range where arccos loses precision.
    """
    cosine = float(np.clip((np.trace(A) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def load_knife_mount(path, key="T_G_knife"):
    """The knife mount from a json file, made orthonormal.

    Args:
        path (str): the json file.
        key (str): the json key of the 4×4 transform.

    Returns:
        A dict with "T" (the orthonormal 4×4: what the runner uses), "T_raw" (the file's 4×4), "file_sha256" (of the file's bytes),
        "T_sha256" (of T, see matrix_sha256), "raw_det", "raw_rtr_offdiag_max" (the largest off-diagonal entry of RᵀR for the raw
        rotation), "correction_deg" (the trace-formula angle between the raw rotation and T's), "moved_mm_at_blade_tip" and
        "moved_mm_at_edge_mid" (how far the correction moves the knife-frame point at x = 0.16 m and at x = 0.050 m).

    Raises:
        ValueError: when the shape is not 4×4, when the raw rotation's determinant is not positive (a reflection or a singular matrix
            has no meaningful nearest rotation), or when the corrected rotation is not orthonormal to ORTHO_TOL.
    """
    with open(path, "rb") as fh:
        raw_bytes = fh.read()
    T_raw = np.array(json.loads(raw_bytes.decode("utf-8"))[key], dtype=float)
    if T_raw.shape != (4, 4):
        raise ValueError(f"{path}: {key} must be a 4×4 transform, not shape {T_raw.shape}")
    R_raw = T_raw[:3, :3]
    raw_det, _ = orthogonality(R_raw)
    if raw_det <= 0.0:
        raise ValueError(f"{path}: the rotation part has determinant {raw_det}, so it is a reflection or singular and has no "
                         "meaningful nearest rotation")
    gram = R_raw.T @ R_raw
    raw_offdiag = float(np.max(np.abs(gram - np.diag(np.diag(gram)))))
    P = nearest_rotation(R_raw)
    if not is_orthonormal(P):
        raise ValueError(f"{path}: the corrected rotation is not orthonormal (det and deviation {orthogonality(P)})")
    T = np.eye(4)
    T[:3, :3] = P
    T[:3, 3] = T_raw[:3, 3]
    diff = P - R_raw
    return {"T": T, "T_raw": T_raw,
            "file_sha256": hashlib.sha256(raw_bytes).hexdigest(), "T_sha256": matrix_sha256(T),
            "raw_det": raw_det, "raw_rtr_offdiag_max": raw_offdiag,
            "correction_deg": _trace_angle_deg(P.T @ R_raw),
            "moved_mm_at_blade_tip": float(np.linalg.norm(diff @ np.array([BLADE_TIP_X_M, 0.0, 0.0]))) * 1000.0,
            "moved_mm_at_edge_mid": float(np.linalg.norm(diff @ np.array([EDGE_MID_X_M, 0.0, 0.0]))) * 1000.0}


def record(result):
    """The json part of a load_knife_mount result: the hashes and the sizes of the correction, without the arrays."""
    keys = ("file_sha256", "T_sha256", "raw_det", "raw_rtr_offdiag_max", "correction_deg", "moved_mm_at_blade_tip",
            "moved_mm_at_edge_mid")
    return {k: (result[k] if isinstance(result[k], str) else float(result[k])) for k in keys}
