# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's two self checks on a joint path (placement rule v9b addendum 4; pure numpy, no simulator).

(i) knife_self: the knife's three collider hulls against every robot link outside the hand. The hand is the links whose URDF chain
holds the wrist motor rev_motor_07. (ii) eye: the wrist camera's eye and its near-plane points against the same links and against the
box under the base (0 inside). The rule's scene samples are not measured here.

The arithmetic is the rule tool's (path_check_v9b4.self_and_eye; without the scene, path_check_v9c.dists), in the same order with the
same operations: the runner's values are compared with the tool's for equality. A distance is measured exactly (GJK) wherever a sphere
bound is under the larger of the bar and the running minimum, so each minimum is exact. Do not reorder or simplify the expressions.

The runner measures each unit of motion before it runs it (UnitGate, called by elrobot_path's planner): the joints are solved along the
unit's final knife poses from the joints the arm's solver holds, which is the chain the execution solves.
"""

import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

TWOARM = Path(__file__).resolve().parents[1] / "elrobot" / "twoarm"
if str(TWOARM) not in sys.path:  # the two-arm modules import one another by their bare names
    sys.path.insert(0, str(TWOARM))

import arm_ik  # noqa: E402
import convex_distance as CD  # noqa: E402
import elrobot_kin  # noqa: E402
import exact_clearance as XC  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import elrobot_knife as EK  # noqa: E402  (the knives' bundles: each knife's hulls file)

SELF_MM = 10.0  # [hand] (i), path_check_v9b4's bar
EYE_MM = 10.0  # [hand] (ii)
HULLS = TWOARM / "collider_hulls.npz"
HAND_JOINT = "rev_motor_07"  # a link whose chain holds this joint is the hand
SCENE_NOT_MEASURED = "재지 않음"
PED_CLEAR_M = 0.010  # [hand] h_ped's bar (path_check_v9)
GATES = ("stop", "record")  # stop: a unit under a bar is not run. record: it is run, and the episode's record says so (a plumbing run)

_hw = 0.01 * (20.955 / 2) / 24.0  # the near plane at 0.01 m: half the width of the 24 mm lens on a 20.955 mm aperture
CAM_PTS = np.array([[0, 0, 0], [0, 0, -0.01], [_hw, _hw, -0.01], [-_hw, _hw, -0.01], [_hw, -_hw, -0.01], [-_hw, -_hw, -0.01]], float)


def cam_pts_for_focal(focal_mm=None):
    """Near-plane camera test points for a given focal length [mm] (None or 24.0 returns exact CAM_PTS)."""
    if focal_mm is None or abs(float(focal_mm) - 24.0) < 1e-9:
        return CAM_PTS
    hw = 0.01 * (20.955 / 2) / float(focal_mm)
    return np.array([[0, 0, 0], [0, 0, -0.01], [hw, hw, -0.01], [-hw, hw, -0.01], [hw, -hw, -0.01], [-hw, -hw, -0.01]], float)

_GEOMETRY = {}  # a hull file -> its geometry, each loaded once


def hulls_of(knife=None):
    """The hull file of a knife (elrobot_knife.KNIFES key); the default knife's is HULLS, the two-arm scripts' file."""
    return str(HULLS) if knife is None else EK.get(knife)["hulls"]["path"]


def geometry(knife=None):
    """The robot, the links measured against (all but the hand, in the hull file's order) and the knife's parts, loaded once for each hull
    file. A knife named by its key reads its own hull file, checked against the sha256 the knife pins (never another knife's hulls)."""
    path = hulls_of(knife)
    if path not in _GEOMETRY:
        if knife is not None:
            EK.check_file(EK.get(knife)["hulls"], "the knife's hulls")
        robot = elrobot_kin.Robot()
        hulls = XC.ExactClearance(path, shape="usd")
        hand = {n for n in hulls.links if HAND_JOINT in robot.chain(n)}
        own = {n: p for n, p in hulls.links.items() if n not in hand}
        _GEOMETRY[path] = {"robot": robot, "hand": hand, "own": own, "knife": dict(hulls.knife), "links": dict(hulls.links)}
    return _GEOMETRY[path]


def self_eye(qs, B, T_G_knife, T_G_cam, ped_lo_hi, scene_clearance=None, labels=None, knife=None, focal_mm=None):
    """The minima of (i) and (ii) over every pose of a joint path.

    Args:
        qs: (N, 7) joint angles [rad], in arm_ik's order.
        B: The base link's world pose (4x4).
        T_G_knife: The knife's mount on Gripper_Base_v1_1 (4x4).
        T_G_cam: The wrist camera's mount on Gripper_Base_v1_1 (4x4).
        ped_lo_hi: (lo, hi), the box under the base in the base frame (elrobot_onearm.pedestal_box_entry's); None when the base
            stands on the table and there is no box.
        scene_clearance: Must be None: the scene part of the eye check is not ported.
        labels: One name per pose; when given, each minimum with a pose gets its ``label``.
        knife: The knife's key (elrobot_knife.KNIFES): its hulls are the ones measured. The default knife's without it.

    Returns:
        {"knife_self": {mm, pose, link, knife_part}, "eye": {mm, pose, mesh}, "poses_measured": N, "scene": SCENE_NOT_MEASURED}.
        ``mm`` is rounded to 3 decimals. It is None when no distance was measured, which happens only for an empty path.

    Raises:
        NotImplementedError: scene_clearance is given.
    """
    if scene_clearance is not None:
        raise NotImplementedError("the scene part of the eye check is not ported")
    g = geometry(knife)
    robot, own, knife = g["robot"], g["own"], g["knife"]
    qs = np.asarray(qs, float)
    Binv = np.linalg.inv(B)
    lo, hi = (None, None) if ped_lo_hi is None else (np.asarray(v, float) for v in ped_lo_hi)
    ks = {"mm": math.inf, "pose": None, "link": None, "knife_part": None}
    ey = {"mm": math.inf, "pose": None, "mesh": None}
    for i in range(len(qs)):
        Tl, _ = robot.fk(arm_ik._joints(qs[i]))
        G = B @ Tl["Gripper_Base_v1_1"]
        K = G @ T_G_knife
        kparts = [(kn, p.points @ K[:3, :3].T + K[:3, 3], K[:3, :3] @ p.center + K[:3, 3], p.radius) for kn, p in knife.items()]
        cam = G @ T_G_cam
        cam_pts = cam_pts_for_focal(focal_mm)
        eyes = cam_pts @ cam[:3, :3].T + cam[:3, 3]
        cut_k = max(1e-3 * SELF_MM, 1e-3 * ks["mm"])
        cut_e = max(1e-3 * EYE_MM, 1e-3 * ey["mm"])
        for ln, part in own.items():
            T = B @ Tl[ln]
            lc = T[:3, :3] @ part.center + T[:3, 3]
            lp = None
            for kn, kpts, kc, kr in kparts:
                if np.linalg.norm(kc - lc) - kr - part.radius < cut_k:
                    lp = part.points @ T[:3, :3].T + T[:3, 3] if lp is None else lp
                    dk = 1e3 * CD.gjk_distance(kpts, lp)[0]
                    if dk < ks["mm"]:
                        ks.update(mm=dk, pose=i, link=ln, knife_part=kn)
            if float(np.linalg.norm(eyes - lc, axis=1).min()) - part.radius < cut_e:
                lp = part.points @ T[:3, :3].T + T[:3, 3] if lp is None else lp
                de = 1e3 * min(CD.gjk_distance(x[None], lp)[0] for x in eyes)
                if de < ey["mm"]:
                    ey.update(mm=de, pose=i, mesh=ln)
        if lo is None:
            continue
        eb = Binv[:3, :3] @ eyes.T + Binv[:3, 3:4]
        dp = 1e3 * float(np.linalg.norm(np.maximum(np.maximum(lo[:, None] - eb, 0.0), eb - hi[:, None]), axis=0).min())
        if dp < ey["mm"]:
            ey.update(mm=dp, pose=i, mesh="pedestal")
    for r in (ks, ey):
        r["mm"] = None if math.isinf(r["mm"]) else round(float(r["mm"]), 3)
        if labels is not None and r["pose"] is not None:
            r["label"] = labels[r["pose"]]
    return {"knife_self": ks, "eye": ey, "poses_measured": int(len(qs)), "scene": SCENE_NOT_MEASURED}


def chain_revolute(link, knife=None):
    """The moving joints between base_link and link, base first (path_check_v9a.chain_revolute)."""
    parents = {j["child"]: (n, j) for n, j in geometry(knife)["robot"].joints.items()}
    out, cur = [], link
    while cur in parents:
        n, j = parents[cur]
        if j["type"] != "fixed":
            out.append(n)
        cur = j["parent"]
    return out[::-1]


def installation_links(knife=None):
    """The links h_ped leaves out (path_check_v9a): the ones only the first joint moves, base_link among them. They are how the
    robot stands on the box; the first joint is the one every arm link's chain starts with."""
    links = geometry(knife)["links"]
    firsts = {chain_revolute(n, knife)[0] for n in links if chain_revolute(n, knife)}
    if len(firsts) != 1:
        raise RuntimeError(f"the links' chains do not share one first joint: {sorted(firsts)}")
    return tuple(n for n in links if set(chain_revolute(n, knife)) <= firsts)


def h_ped(qs, B, T_G_knife, ped_lo_hi, knife=None):
    """The rule's pedestal clearance over a joint path (path_check_v9.ped_clearance with path_check_v9a's links, as
    path_check_v9c.dists records it): every robot link but the installation links, and the knife, against the box under the base.

    A part is measured exactly (GJK) only where its sphere's bound is under PED_CLEAR_M; otherwise the bound stands for it. So a
    minimum under 10 mm is exact, and one above it is a lower bound of the true distance. Do not reorder or simplify.

    Returns:
        {"mm": rounded to 3 decimals or None for an empty path, "pose", "part"}.
    """
    g = geometry(knife)
    excluded = set(installation_links(knife))
    robot, knife = g["robot"], g["knife"]
    links = {n: p for n, p in g["links"].items() if n not in excluded}
    if ped_lo_hi is not None:
        lo, hi = (np.asarray(v, float) for v in ped_lo_hi)
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        corners_w = corners @ B[:3, :3].T + B[:3, 3]
        Binv = np.linalg.inv(B)
    else:
        lo = hi = corners_w = Binv = None
    best = (math.inf, None, None)
    for i, q in enumerate(qs):
        Tl, _ = robot.fk(arm_ik._joints(np.asarray(q, float)))
        placed = [(n, B @ Tl[n], p) for n, p in links.items() if n in Tl]
        Kw = B @ Tl["Gripper_Base_v1_1"] @ T_G_knife
        placed += [(n, Kw, p) for n, p in knife.items()]
        for name, T, part in placed:
            c_w = T[:3, :3] @ part.center + T[:3, 3]
            if ped_lo_hi is not None:
                c_b = Binv[:3, :3] @ c_w + Binv[:3, 3]
                bound = float(np.linalg.norm(np.maximum(np.maximum(lo - c_b, 0.0), c_b - hi))) - part.radius
                if bound >= PED_CLEAR_M:
                    d = bound
                else:
                    d = CD.gjk_distance(part.points @ T[:3, :3].T + T[:3, 3], corners_w)[0]
            else:
                # No pedestal box (base on counter z=0): distance to counter top half-space z <= 0
                bound = float(c_w[2]) - part.radius
                if bound >= PED_CLEAR_M:
                    d = bound
                else:
                    pts_w = part.points @ T[:3, :3].T + T[:3, 3]
                    d = max(0.0, float(np.min(pts_w[:, 2])))
            if d < best[0]:
                best = (float(d), name, i)
    mm = None if math.isinf(best[0]) else round(float(1e3 * best[0]), 3)
    return {"mm": mm, "pose": best[2], "part": best[1]}


def under_bar(measured):
    """("(i)", ...) or ("(ii)", ...) for the first check under its bar, else None. As the rule: the rounded value, (i) first."""
    ks, ey = measured["knife_self"], measured["eye"]
    if ks["mm"] is not None and ks["mm"] < SELF_MM:
        return "(i)", "knife_self", ks, ks["link"]
    if ey["mm"] is not None and ey["mm"] < EYE_MM:
        return "(ii)", "eye", ey, ey["mesh"]
    return None


class SelfEyeRejected(RuntimeError):
    """A unit of motion whose planned path comes under a bar: it is not run. ``why`` is the outcome's line."""

    def __init__(self, unit, why):
        super().__init__(why)
        self.unit, self.why = unit, why


class UnitGate:
    """Measures each unit of one episode before it runs and keeps the records.

    With ``mode`` "stop" a retimed unit under a bar raises SelfEyeRejected. With "record" it runs, and the summary says the same
    ("ok" False, "why" of the first such unit). The end lift is measured and recorded but never refused: the rule does not measure it,
    so refusing it would make the runner stricter than the rule. The episode's minima are over the retimed units; the end lift's are
    kept apart.

    Args:
        solve_E: ``solve_E(q_prev, E_world)`` -> the joints for a hand target from the joints before it: the arm's per-step IK.
        B, T_G_knife, T_G_cam, ped_lo_hi: As self_eye's.
        mode: One of GATES.
        knife: The knife's key (elrobot_knife.KNIFES), for its hulls; the default knife's without it.
    """

    def __init__(self, solve_E, B, T_G_knife, T_G_cam, ped_lo_hi, mode="stop", knife=None, focal_mm=None):
        if mode not in GATES:
            raise ValueError(f"the gate is one of {GATES}, not {mode!r}")
        self.mode = mode
        self.knife = knife
        self.focal_mm = focal_mm
        self.solve_E = solve_E
        self.B = np.asarray(B, float)
        self.T_G_knife = np.asarray(T_G_knife, float)
        self.T_G_cam = np.asarray(T_G_cam, float)
        self.ped_lo_hi = ped_lo_hi
        self.last_q = None  # the latest unit's measured joint path (for the tests)
        self._units, self._why, self._refused, self._under = [], None, None, []

    def joints(self, E_poses, q0):
        """The joints along the hand targets, each solved from the one before, the first from q0."""
        q = np.asarray(q0, float)
        out = np.empty((len(E_poses), len(q)))
        for j, E in enumerate(E_poses):
            q = np.asarray(self.solve_E(q, E), float)
            out[j] = q
        return out

    def check(self, unit, E_poses, labels, q0, *, end_lift=False):
        """Measures the unit's path; E_poses are the hand targets in the order they will be run, q0 the solver's joints now.

        Raises:
            SelfEyeRejected: the gate stops, and a retimed unit is under a bar.
        """
        t0 = time.perf_counter()
        q = self.joints(E_poses, q0)
        m = self_eye(q, self.B, self.T_G_knife, self.T_G_cam, self.ped_lo_hi, labels=list(labels), knife=self.knife, focal_mm=self.focal_mm)
        record = {"unit": unit, "end_lift": bool(end_lift), "poses": m["poses_measured"], "knife_self": m["knife_self"], "eye": m["eye"],
                  "seconds": round(time.perf_counter() - t0, 3), "run": True}
        self.last_q = q
        bad = under_bar(m)
        if bad is not None and not end_lift:
            tag, name, value, part = bad
            why = f"{tag} {name} {value['mm']:.1f} mm {part} ({unit}, {value.get('label')})"
            self._why = why if self._why is None else self._why
            self._under.append(unit)
            if self.mode == "stop":
                record["run"] = False
                self._units.append(record)
                self._refused = unit
                raise SelfEyeRejected(unit, why)
        self._units.append(record)

    @property
    def refused(self):
        """Whether a unit was refused since the last take."""
        return self._refused is not None

    def take(self):
        """(the outcome's ``rule_self_eye``, the units' records) since the last take; the gate starts again."""
        retimed = [u for u in self._units if not u["end_lift"]]
        lift = next((u for u in self._units if u["end_lift"]), None)

        def least(name):
            found = [(u[name]["mm"], k, u) for k, u in enumerate(retimed) if u[name]["mm"] is not None]
            if not found:
                return None
            _, _, u = min(found, key=lambda f: f[:2])
            return {**u[name], "unit": u["unit"]}

        summary = {"ok": self._why is None, "why": self._why, "gate": self.mode, "refused_unit": self._refused,
                   "units_under_bar": self._under, "units": len(retimed),
                   "knife_self": least("knife_self"), "eye": least("eye"),
                   "end_lift": None if lift is None else {k: lift[k] for k in ("knife_self", "eye", "poses")},
                   "end_lift_under_bar": None if lift is None else under_bar(lift) is not None,
                   "seconds": round(sum(u["seconds"] for u in self._units), 3)}
        units = self._units
        self._units, self._why, self._refused, self._under = [], None, None, []
        return summary, units


def apply_to_outcome(outcome, summary, dicing):
    """Puts ``rule_self_eye`` into an episode's outcome; an episode with a unit under a bar fails, whatever its readings say (with
    the "record" gate too, so such an episode is never selected as a demonstration; its readings stay in the outcome)."""
    outcome["rule_self_eye"] = summary
    if not summary["ok"]:
        outcome["success"] = False
        if dicing:
            outcome["dice_basic"], outcome["dice_strict"] = False, False


def apply_refusal(outcome, refused, dicing):
    """Puts ``refused`` (elrobot_timing.refusal: the plan budget ran out) into an episode's outcome; such an episode fails, whatever its
    readings say, and is never selected as a demonstration."""
    outcome["refused"] = refused
    outcome["success"] = False
    if dicing:
        outcome["dice_basic"], outcome["dice_strict"] = False, False


def write_refused_episode(out, log, info, gate, dicing, timing=None, refused=None):
    """The record of an episode refused before its first recorded step: ``ep_XXXXX.json`` without an npz, and its log line.
    ``timing`` is the outcome's time split (elrobot_timing), when the run keeps one. ``refused`` is the plan budget's refusal, when that
    is why."""
    summary, units = gate.take()
    outcome = {"success": False, "physics_steps": 0, "ticks": 0}
    if timing is not None:
        outcome["timing"] = timing
    apply_to_outcome(outcome, summary, dicing)
    if refused is not None:
        apply_refusal(outcome, refused, dicing)
    info = {**info, "outcome": outcome, "self_eye": units}
    (Path(out) / f"ep_{info['seed']:05d}.json").write_text(json.dumps(info, indent=1))
    log.write(json.dumps(info) + "\n")
    log.flush()
    print(f"[eps] seed {info['seed']}: " + json.dumps(outcome), flush=True)


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def setup_record(mode="stop", knife=None):
    """The gate, the bars, the hand links and the md5 of every file the check reads (the hull file of ``knife``), for setup.json."""
    return {"gate": mode, "gate_record": "record: a unit under a bar runs, and success, dice_basic and dice_strict are still False, so "
                                          "the episode is never selected as a demonstration; its readings stay in the outcome",
            "self_mm": SELF_MM, "eye_mm": EYE_MM, "hand_links": sorted(geometry(knife)["hand"]), "own_links": sorted(geometry(knife)["own"]),
            "scene": SCENE_NOT_MEASURED, "background_mesh_in_obstacles": False, "end_lift": "measured and recorded, never refused",
            "why_format": "(i) knife_self D mm LINK (UNIT, LABEL): the rule's tool names its path phase P1-P5 and the label; the runner "
                          "judges a unit before it runs, so it names the unit",
            "md5": {Path(p).name: _md5(p) for p in (hulls_of(knife), CD.__file__, XC.__file__, arm_ik.__file__, elrobot_kin.__file__,
                                                    elrobot_kin.URDF, __file__)}}
