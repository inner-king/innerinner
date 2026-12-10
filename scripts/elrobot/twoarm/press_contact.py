# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contacts of one physics step between the left arm and the tofu box (coder 2, 2026-11-14; the code lead's diagnosis of the first crash
check: the simulator reports a left-arm pair that lies within its contact offset with zero impulse, and that is not a contact).

A report is one entry of a left link's contact list whose bodies include the tofu box. A report is a contact when its impulse is positive:
the solver applied it. Only those reports feed the press contact flag (the controller's early-contact check and the failure labels), the press
force (the sum of |n . J| / dt over the jaws' contacts, press_checks.normal_force_N), the 1b measure (the sum of |J| / dt over the same), the
contact normals and points (the gate's conditions 3 and 4) and the other-link touch (condition 5). A zero-impulse report is still a box report:
it sets the diagnostic report flag, and the contact record keeps it as a row.

Pure: numpy and press_checks.
"""

import numpy as np

import press_checks

TOFU = "tofu_box"  # the box's body names contain this
ROW_COLUMNS = ("tick", "step_in_tick", "link_index", "px", "py", "pz", "nx", "ny", "nz", "impulse_normal_Ns", "impulse_norm_Ns", "dt_s")
ROW_CAP = 20000  # the record keeps this many rows at most; its json entry says when it cut them


def is_tofu(report):
    """Whether the report is between a left link and the box (the name the box's bodies carry)."""
    return TOFU in str(report["body0"]) or TOFU in str(report["body1"])


def counterpart(report):
    """The box's body name in a box report: the side of the pair that carries the box's name."""
    return str(report["body0"]) if TOFU in str(report["body0"]) else str(report["body1"])


def impulse_norm(report):
    """The magnitude of the report's impulse [N·s]."""
    return float(np.linalg.norm(np.asarray(report["impulse"], dtype=float).reshape(3)))


def step_contacts(reports, jaw_links):
    """The step's contacts from its reports (every left link's; each report names its link in report["link"]).

    Each report is a dict: link, body0, body1 (str), normal (3,), impulse (3,) [N·s], position (3,) [m] and dt (s; the time the impulse is spread
    over). Reports that are not between a left link and the box are ignored. A box report with a positive impulse is a contact; one with zero
    impulse is not, whatever its distance.

    Args:
        reports: the step's reports.
        jaw_links: the names of the two jaw end links.

    Returns:
        dict: report_seen (any box report, zero impulse included), unloaded (how many box reports have zero impulse), contact (a jaw has a
        box report with a positive impulse), force (N: the sum of |n . J| / dt over the jaws' contacts), force_1b (N: the sum of |J| / dt over
        them), normals and points (the jaws' contacts), other (a left link other than the jaws has a box report with a positive impulse).
    """
    box = [r for r in reports if is_tofu(r)]
    loaded = [r for r in box if impulse_norm(r) > 0.0]
    jaw = [r for r in loaded if r["link"] in jaw_links]
    force = float(sum(press_checks.normal_force_N([r["normal"]], [r["impulse"]], float(r["dt"])) for r in jaw))
    force_1b = float(sum(impulse_norm(r) / float(r["dt"]) for r in jaw))
    return {"report_seen": bool(box), "unloaded": len(box) - len(loaded), "contact": bool(jaw), "force": force, "force_1b": force_1b,
            "normals": [[float(v) for v in r["normal"]] for r in jaw], "points": [[float(v) for v in r["position"]] for r in jaw],
            "links": [str(r["link"]) for r in jaw],
            "forces": [float(press_checks.normal_force_N([r["normal"]], [r["impulse"]], float(r["dt"]))) for r in jaw],
            "other": any(r["link"] not in jaw_links for r in loaded)}


def report_rows(reports, link_index, tick, step_in_tick):
    """The contact record's rows of one physics step: one per box report, zero impulse included, in ROW_COLUMNS order.

    The link is its index in link_index (the json's table of the left links). impulse_normal_Ns is n . J with its sign (the force uses its
    magnitude); impulse_norm_Ns is |J|. A link missing from link_index raises KeyError: the table is every left link, so that is a bug.
    """
    rows = []
    for r in reports:
        if not is_tofu(r):
            continue
        n = np.asarray(r["normal"], dtype=float).reshape(3)
        J = np.asarray(r["impulse"], dtype=float).reshape(3)
        p = np.asarray(r["position"], dtype=float).reshape(3)
        rows.append([float(tick), float(step_in_tick), float(link_index[r["link"]]), *(float(v) for v in p), *(float(v) for v in n),
                     float(n @ J), float(np.linalg.norm(J)), float(r["dt"])])
    return rows


def counterparts(reports):
    """The set of box body names over a step's box reports; the record lists the set once, for the whole episode."""
    return {counterpart(r) for r in reports if is_tofu(r)}


def contact_array(rows, cap=ROW_CAP):
    """The contact record's array and its json entry.

    Args:
        rows: the rows of report_rows over the episode's steps, in order.
        cap: the most rows the array keeps; the rest are counted, not stored.

    Returns:
        (np.ndarray, dict): the first cap rows as an (N, 12) float32 array, and the entry: columns, rows (all of them), kept, cap and truncated.
    """
    kept = rows[:int(cap)]
    arr = np.array(kept, dtype=np.float32).reshape(-1, len(ROW_COLUMNS))
    return arr, {"columns": list(ROW_COLUMNS), "rows": len(rows), "kept": len(kept), "cap": int(cap), "truncated": len(rows) > int(cap)}
