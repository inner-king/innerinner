# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The press plate's edge sag (W6b, coder 1, 2026-11-15; REQUEST_T2_mpm_ko.md 덧붙임 2, sha256 앞 12자 8515c4e4c6cc, record only).

The sag of the tofu's edge along the plate: the top particles beside the plate's -v and -u edges, and a far group, are chosen once at
the reference step (the last physics step of P2s, where the plate hovers 1.0 mm above the top face and has not touched it). Each tick
then records, for the chosen particles only, how far each has gone down from its own reference height: sag = z(ref) - z(tick) [mm,
down is +]. The runner gives the chosen particles' z at each tick; this module keeps no full particle array.

The plate frame (u along the blade, v along the slices; origin at the plate's underside centre, turned by the plate's yaw):
    -v band: |u| <= 3.0 mm and v < -9.4 mm      (the plate's -v edge out to the tofu's -v end face)
    -u band: |v| <= 9.4 mm and u < -3.0 mm      (the plate's -u edge out to the tofu's -u side)
    far:     distance from the plate footprint rectangle >= 20 mm and distance from the R3b knife plane >= 10 mm
Each band takes its top layer only: particles higher than (the band's highest particle z - 1.0 mm). 1.0 mm is half the 2 mm spacing,
so the +-0.2 mm placement jitter does not change the layer. The far group takes its top layer over all far candidates.

Per band and tick, four values: max (the largest sag in the band), mean, near (the particles within 2 mm of the plate's edge, measured
at the reference, mean) and face (the particles within 2 mm of the band's farthest particle, mean). The far group gives its mean.

length_mm of a band = its farthest particle's distance from the plate edge + 1.0 mm. axis_check is True when every band's length is within
2 mm of the batch's edge distance (expected_edge_mm, 8 or 12 mm, given by the caller); a band with no particles makes it False.

The gate window and the R3b end are given as row numbers by the caller (the measured ticks of P4 from st.ticks, see the record schema);
the rows outside the window are NaN in the arrays. The json summary leaves out a key whose source is missing (no particle in a band, no
R3b row, no far particle): json has no NaN and the schema has no null here (T2_RECORD_SCHEMA_ko.md §0).
"""

import math

import numpy as np

#: The plate's half sizes in its frame [mm] (the footprint 6.0 x 18.8 mm).
HALF_U_MM = 3.0
HALF_V_MM = 9.4
#: The layer depth below each band's highest particle [mm]: half the 2 mm spacing.
TOP_LAYER_MM = 1.0
#: The far group's distances [mm].
FAR_RECT_MM = 20.0
FAR_KNIFE_MM = 10.0
#: Near and face widths [mm].
NEAR_MM = 2.0
FACE_MM = 2.0
#: The distance limits are compared in whole micrometres (1 µm), so that a limit of 2 mm lands exactly on the 2000 µm integer
#: (a float distance of 2.0 mm can come out as 1.999999999999998 mm). The rounding is 1 µm, far below the placement's 0.2 mm.
UM_PER_MM = 1000
#: The axis check's tolerance [mm].
AXIS_TOL_MM = 2.0
#: The bands, in the order the arrays use.
BANDS = ("minus_v", "minus_u")
STATS = ("max", "mean", "near", "face")


def _plate_frame(centre_m, yaw_rad, points_m):
    """(u, v) [mm] of points (N, 3) in the plate frame, with the origin at the underside centre [m]."""
    c = np.asarray(centre_m, dtype=float).reshape(3)
    d = np.asarray(points_m, dtype=float).reshape(-1, 3) - c
    uh = np.array([math.cos(yaw_rad), math.sin(yaw_rad)])
    vh = np.array([-math.sin(yaw_rad), math.cos(yaw_rad)])
    return 1e3 * (d[:, 0] * uh[0] + d[:, 1] * uh[1]), 1e3 * (d[:, 0] * vh[0] + d[:, 1] * vh[1])


def _top_layer(indices, z_mm, layer_mm=TOP_LAYER_MM):
    """The indices whose z is above (the highest z - layer), i.e. the top layer of the group."""
    if len(indices) == 0:
        return np.array([], dtype=int)
    top = np.max(z_mm[indices])
    return indices[z_mm[indices] > top - layer_mm]


class EdgeSag:
    """The chosen particles and their reference heights, and the sag of each tick.

    Args:
        positions_ref: (N, 3) the particles' kitchen positions at the reference step [m].
        plate_centre: (3,) the plate's underside centre at the reference step, kitchen frame [m].
        plate_yaw: the plate's yaw [rad].
        knife_plane: (point (3,), normal (3,)) the R3b knife plane in the kitchen frame [m]; its distance is the far group's
            second condition. None when the far group is not wanted (then the far group is empty).
        expected_edge_mm: {"minus_v": e, "minus_u": e} the batch's edge distances [mm] (8 or 12), required.
        ref_step: the reference physics step (the last of P2s), kept for the summary.
    """

    def __init__(self, positions_ref, plate_centre, plate_yaw, expected_edge_mm, knife_plane=None, ref_step=None):
        if not isinstance(expected_edge_mm, dict) or set(expected_edge_mm) != set(BANDS):
            raise ValueError(f"expected_edge_mm needs the two bands {BANDS}")
        P = np.asarray(positions_ref, dtype=float).reshape(-1, 3)
        self.ref_step = ref_step
        self.expected_edge_mm = {b: float(expected_edge_mm[b]) for b in BANDS}
        self.z_ref_mm = 1e3 * P[:, 2]
        u, v = _plate_frame(plate_centre, plate_yaw, P)
        self._u, self._v = u, v
        # the far group's distance from the footprint rectangle
        du = np.maximum(np.abs(u) - HALF_U_MM, 0.0)
        dv = np.maximum(np.abs(v) - HALF_V_MM, 0.0)
        rect_dist = np.hypot(du, dv)
        if knife_plane is not None:
            point, normal = (np.asarray(x, dtype=float).reshape(3) for x in knife_plane)
            n = normal / np.linalg.norm(normal)
            knife_dist = 1e3 * np.abs((P - point) @ n)
        else:
            knife_dist = np.zeros(len(P))
        in_minus_v = (np.abs(u) <= HALF_U_MM) & (v < -HALF_V_MM)
        in_minus_u = (np.abs(v) <= HALF_V_MM) & (u < -HALF_U_MM)
        rect_um = np.rint(rect_dist * UM_PER_MM)
        knife_um = np.rint(knife_dist * UM_PER_MM)
        far_cand = (rect_um >= FAR_RECT_MM * UM_PER_MM) & (knife_um >= FAR_KNIFE_MM * UM_PER_MM) if knife_plane is not None else np.zeros(len(P), bool)
        self.bands = {
            "minus_v": _top_layer(np.flatnonzero(in_minus_v), self.z_ref_mm),
            "minus_u": _top_layer(np.flatnonzero(in_minus_u), self.z_ref_mm),
        }
        self.far = _top_layer(np.flatnonzero(far_cand), self.z_ref_mm)
        # the distances from the plate's edge, fixed at the reference
        self._edge_d = {"minus_v": -HALF_V_MM - v, "minus_u": -HALF_U_MM - u}
        self._edge_um = {name: np.rint(d * UM_PER_MM) for name, d in self._edge_d.items()}
        self.indices = [int(i) for b in BANDS for i in self.bands[b]] + [int(i) for i in self.far]
        self._offsets = {}
        start = 0
        for name in BANDS + ("far",):
            group = self.bands[name] if name != "far" else self.far
            self._offsets[name] = (start, start + len(group))
            start += len(group)
        self.rows = {}  # tick -> {"bands": {band: {stat: value}}, "far": value}

    # -- per tick ---------------------------------------------------------------------------------

    def _group_sag(self, name, sag_mm):
        lo, hi = self._offsets[name]
        return sag_mm[lo:hi]

    def record(self, tick, z_sel_m, in_window=True):
        """Records one tick from the chosen particles' z [m], in the order of ``indices``. Outside the window the tick is NaN."""
        if not in_window:
            self.rows[int(tick)] = None
            return None
        z = 1e3 * np.asarray(z_sel_m, dtype=float).reshape(-1)
        if z.size != len(self.indices):
            raise ValueError(f"expected {len(self.indices)} chosen z values, got {z.size}")
        ref = self.z_ref_mm[np.asarray(self.indices, dtype=int)]
        sag = ref - z  # down is positive
        row = {"bands": {}, "far": None}
        for name in BANDS:
            idx = self.bands[name]
            if len(idx) == 0:
                row["bands"][name] = None
                continue
            s = self._group_sag(name, sag)
            d = self._edge_um[name][idx]
            near = s[(d >= 0.0) & (d <= NEAR_MM * UM_PER_MM)]
            face = s[d >= np.max(d) - FACE_MM * UM_PER_MM]
            row["bands"][name] = {
                "max": float(np.max(s)), "mean": float(np.mean(s)),
                "near": float(np.mean(near)) if near.size else math.nan,
                "face": float(np.mean(face)) if face.size else math.nan,
            }
        if len(self.far):
            row["far"] = float(np.mean(self._group_sag("far", sag)))
        self.rows[int(tick)] = row
        return row

    # -- the arrays and the summary ------------------------------------------------------------------

    def npz_arrays(self, n_ticks):
        """(T, 2, 4) the sag per tick, band by band, stat by stat (NaN where not recorded or the band is empty), and (T,) the far
        mean. The axes are (minus_v, minus_u) and (max, mean, near, face)."""
        per = np.full((n_ticks, 2, 4), math.nan)
        far = np.full(n_ticks, math.nan)
        for t, row in self.rows.items():
            if t >= n_ticks or row is None:
                continue
            for b, name in enumerate(BANDS):
                stats = row["bands"].get(name)
                if stats:
                    per[t, b, :] = [stats[s] for s in STATS]
            if row["far"] is not None:
                far[t] = row["far"]
        return per, far

    def _band_keys(self, name):
        idx = self.bands[name]
        if len(idx) == 0:
            return None
        d = self._edge_um[name][idx]
        return {"n": int(len(idx)), "length_mm": float((np.max(d) + 1.0 * UM_PER_MM) / UM_PER_MM)}

    def summary(self, gate_rows, r3b_end_row, phase_of_row=None):
        """The json summary (press_edge_sag_mm). gate_rows: the tick rows of the gate window (the measured P4 ticks 2-5); r3b_end_row:
        the R3b end tick's row; phase_of_row: optional {row: phase name} for press_max. A band with no particles has no keys; the
        axis check is then False."""
        out = {"ref_step": self.ref_step}
        axis_ok = True
        for name in BANDS:
            keys = self._band_keys(name)
            if keys is None:
                axis_ok = False
                continue
            length_um = np.rint(keys["length_mm"] * UM_PER_MM)
            expected_um = np.rint(self.expected_edge_mm[name] * UM_PER_MM)
            keys["axis_ok"] = bool(abs(length_um - expected_um) <= AXIS_TOL_MM * UM_PER_MM)
            axis_ok = axis_ok and keys["axis_ok"]
            # A key whose source is missing is left out (T2_RECORD_SCHEMA §0): no null in the summary.
            for key, stats in (("gate", self._window_mean(name, gate_rows)), ("r3b_end", self._row_stats(name, r3b_end_row))):
                if stats is not None:
                    keys[key] = stats
            best, best_row = None, None
            for t, row in self.rows.items():
                if row is None or not row["bands"].get(name):
                    continue
                v = row["bands"][name]["max"]
                if best is None or v > best:
                    best, best_row = v, t
            if best is not None:
                press_max = {"mm": float(best), "tick": int(best_row)}
                phase = (phase_of_row or {}).get(best_row)
                if phase is not None:
                    press_max["phase"] = phase
                keys["press_max"] = press_max
            out[name] = keys
        out["axis_check"] = bool(axis_ok)
        far_keys = {}
        if len(self.far):
            for key, value in (("gate", self._far_window_mean(gate_rows)), ("r3b_end", self._far_row(r3b_end_row))):
                if value is not None:
                    far_keys[key] = value
        if far_keys:
            out["far"] = far_keys
        return out

    def _row_stats(self, name, row):
        """The four stats of one tick's band, the finite ones only (a NaN stat is left out, not written as null)."""
        r = self.rows.get(row)
        if not r or not r["bands"].get(name):
            return None
        stats = {s: float(r["bands"][name][s]) for s in STATS if math.isfinite(r["bands"][name][s])}
        return stats or None

    def _window_mean(self, name, rows):
        """The mean over the window's ticks of each finite stat; a stat with no finite value is left out."""
        vals = [self.rows[t]["bands"][name] for t in rows if self.rows.get(t) and self.rows[t]["bands"].get(name)]
        if not vals:
            return None
        stats = {}
        for s in STATS:
            finite = [v[s] for v in vals if math.isfinite(v[s])]
            if finite:
                stats[s] = float(np.mean(finite))
        return stats or None

    def _far_row(self, row):
        r = self.rows.get(row)
        if not r or r["far"] is None or not math.isfinite(r["far"]):
            return None
        return float(r["far"])

    def _far_window_mean(self, rows):
        vals = [self.rows[t]["far"] for t in rows if self.rows.get(t) and self.rows[t]["far"] is not None]
        vals = [v for v in vals if math.isfinite(v)]
        return float(np.mean(vals)) if vals else None
