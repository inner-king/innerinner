# SPDX-License-Identifier: Apache-2.0
"""The ElRobot dice's positive control on the CPU: the runner's own code against the placement rule's path check (research 1, v8a).

The reference is research 1's dump of what the rule's tools checked for the chosen base file (placement/v8a_dice_reference_s0-2.npz,
written by placement/v8_work/dice_reference_v8a.py from tools/path_check_v8a.py on the code snapshot src_803a015). Two parts:

1. ``main()`` up to the environment (onearm_generator_harness.run_to_environment) with the base file, its rule file and the scene the
   rule used. The solver is the block the tools use (scene_path.Block: SimConfig's margins and board height). Captured: the frames
   after the tofu spot's shift (elrobot_zcap.shift_frames) and the home pose check_home0 is given (the tofu spot and the cap applied).
2. Per seed, the dice's knife path: the runner's dice_expert and ElRobotPlanner, on a fake run that follows every command exactly (the
   arm's warm start is the per-step IK of the runner) and a fake solver whose particles have the extents the tools assume. The home
   move (home0 to the seed's home, capped) is main's call. Every commanded knife pose is compared with the tools' retimed poses; the
   end lift (not retimed) with theirs.

The limit, stated: the runner places each cut from the particles as they are when the cut starts; the tools model them (a box's
0.2 / 99.8 percentiles, and the second direction longer along the blade by the first direction's kerfs). The fake particles have
exactly those extents, so this control checks the waypoints, the cap, the lifts, the turn and the retiming, not where real particles go.
dice_place is not run here (it reads the environment's objects): its answer (delta, plan) is the reference's, and the runner's own
solver frame for it (planar(centre, shift + delta, yaw) @ W0) is compared with the reference's.
"""

import json, os
import math
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting"), str(ROOT / "tests")]

PLACEMENT = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement'))
REFERENCE = PLACEMENT / "v8a_dice_reference_s0-2.npz"
BASE_JSON = PLACEMENT / "v8a_robot_base_20261129_201531.json"
RULE = PLACEMENT / "RULE_v8a_ko.md"
SCENE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/scenes/lidar_kitchen_full_lidar_boardfit'))
PHOTO = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/kitchen_full_f20293.png'))
GEN = ROOT / "scripts" / "cutting" / "tofu_policy_episodes.py"
FILES = (REFERENCE, BASE_JSON, RULE, SCENE, PHOTO)


def available():
    return all(p.exists() for p in FILES)


_DRAWN = []


def drawn_base_json():
    """v8a with the dice.draw and the two cutting directions the ElRobot's runner now asks for (v8a is not a trial base): the generator's
    own old defaults and the pair (0, -90), so the run draws what the rule's tools drew. The copy is written once per process; v8a itself is only read."""
    if not _DRAWN:
        from onearm_generator_harness import BASE_DICE

        doc = json.loads(BASE_JSON.read_text())
        doc.setdefault("dice", {}).update(BASE_DICE)
        path = Path(tempfile.mkdtemp(prefix="v8a_drawn_")) / BASE_JSON.name
        path.write_text(json.dumps(doc))
        _DRAWN.append(path)
    return _DRAWN[0]


def argv(out, seeds=(0, 3), base_json=None, rule=RULE, mode="dice"):
    """The tools' arguments (gen_a's setup.json, dice_path_v8.dice_args): the boardfit scene, a 23 mm block, 3 + 3 at 0.04 m/s.
    ``base_json``: None for v8a (drawn_base_json)."""
    base_json = drawn_base_json() if base_json is None else base_json
    a = ["--mode", mode, "--seeds", str(seeds[0]), str(seeds[1]), "--dx", "4.0e-3", "--robot-standoff", "0.6", "--robot-side", "stage14",
         "--food-on-board", "--level-board", "--food-height", "0.023", "--fit-support", "tray", "--clear",
         "--approach-ang-speed", "0.4", "--dice", "3", "3", "--dice-descend", "0.04",
         "--scene", str(SCENE), "--photo", str(PHOTO), "--visual-background", "none", "--out", str(out),
         "--robot", "elrobot", "--robot-base-json", str(base_json), "--knife", "v4_handmade",
         "--floor-plane-visible", "0", "--skybox", "og"]
    return a + (["--robot-base-rule", str(rule)] if rule is not None else [])


class Block:
    """scene_path.Block: the solver's block and board height as MPMCuttingSim sets them (SimConfig), without the solver."""

    def __init__(self, material, block_size, knife, config, device="cuda:0", inside=None):
        dx = config.dx
        self.board_z = config.board_cells * dx
        self.block_min = np.array([config.side_margin, config.side_margin, self.board_z])
        self.block_max = self.block_min + np.asarray(block_size, float)
        self.knife_geometry = knife
        self.dt = 1.0 / 120.0
        self.particle_mass, self.n_particles = 0.0, 0


def run_main(tmp, **kw):
    """main() to the environment; returns the harness's capture plus the shifted frames and check_home0's home pose."""
    from onearm_generator_harness import run_to_environment

    import elrobot_onearm as EO
    import elrobot_zcap as ZC

    seen = {}
    real_shift, real_check = ZC.shift_frames, EO.check_home0

    def shift_spy(W0, centre_w, d):
        out = real_shift(W0, centre_w, d)
        seen["W0"], seen["centre_w"], seen["d"] = np.array(out[0]), np.array(out[1]), np.array(d, float)
        return out

    def check_spy(base, home0, **k):
        seen["home0"] = np.array(home0, dtype=float)
        return real_check(base, home0, **k)

    cap = run_to_environment(GEN, argv(tmp / "out", **kw), name="gen_zcap_control", solver_factory=Block,
                             patches=((ZC, "shift_frames", shift_spy), (EO, "check_home0", check_spy)))
    cap["seen"] = seen
    return cap


class FakeSim:
    """What dice_expert reads from the solver: particles (the tools' extents, per direction), the board's height, the knife, the cuts."""

    def __init__(self, sets, counts, board_z, knife):
        self.sets, self.counts, self.board_z, self.knife_geometry = sets, counts, board_z, knife
        self.n_cuts, self.calls = 0, 0

    def positions(self):
        k = self.calls
        self.calls += 1
        return self.sets[0] if k < self.counts[0] else self.sets[1]


def particles(lo, hi, frac, widen_axis=None, widen=0.0, n=501):
    """Points whose 0.2 / 99.8 percentiles per axis are lo + frac * ext and hi - frac * ext exactly (np.percentile's linear rule on n =
    501: positions 1.0 and 499.0; two equal values on each side keep a rounding of the position harmless); ``widen_axis`` gets
    ``widen`` more on both sides (the second direction's kerfs along the blade)."""
    ext = hi - lo
    plo, phi = lo + frac * ext, hi - frac * ext
    cols = []
    for k in range(3):
        a, b = plo[k], phi[k]
        if k == widen_axis:
            a, b = a - widen, b + widen
        v = np.empty(n)
        v[0], v[-1] = a - 1e-3, b + 1e-3  # a stray particle each side, outside the percentiles
        v[1] = v[2] = a
        v[-2] = v[-3] = b
        v[3:-3] = np.linspace(a, b, n - 6)
        cols.append(v)
    return np.stack(cols, axis=1)


class FakeRun:
    """Follows every command exactly: the knife is where it was commanded; the arm's warm start is the runner's per-step IK."""

    def __init__(self, q0, knife0, solve_E, K_in_E):
        self.dt, self.every, self.k = 1.0 / 120.0, 12, 0
        self.arm = types.SimpleNamespace(q_prev=np.asarray(q0, float).copy())
        self.K = np.asarray(knife0, float).copy()
        self.solve_E, self.K_in_E = solve_E, np.asarray(K_in_E, float)
        self.phase, self.hud, self.rows, self.log = "start", "", [], []
        self.planner = None

    def knife_pose(self):
        return self.K.copy()

    def step(self, E_cmd, gripper, K_cmd=None, extra=None):
        E_cmd = np.asarray(E_cmd, float)
        self.arm.q_prev = self.solve_E(self.arm.q_prev, E_cmd)
        self.k += 1
        self.K = E_cmd @ self.K_in_E
        self.log.append({"K": self.K.copy(), "phase": self.phase, "q": np.asarray(self.arm.q_prev, float).copy()})
        return self.K


class LagRun(FakeRun):
    """FakeRun with the drives as a first-order lag: the joints follow the IK's command with time constant TAU_S (the drives' kd/kp,
    62.5 ms) and stand ``sag_rad`` off it when still (a steady offset, as the GPU run's: home0 settled 3.8 mm / 1.1 deg off, the strokes
    20-35 mm), and the knife is where the joints put it (forward kinematics). The command is kept in ``cmd``, as EpisodeRun keeps it. The
    log holds the commanded knife (``K``), the commanded joints (``q``), the hand command (``E``) and the measured knife."""

    TAU_S = 0.0625

    def __init__(self, q0, knife0, solve_E, K_in_E, base_T, T_G_knife, sag_rad=None):
        self.sag = np.zeros(7) if sag_rad is None else np.asarray(sag_rad, float)
        super().__init__(q0, knife0, solve_E, K_in_E)
        import elrobot_onearm as EO

        self._fk = lambda q: EO.solver_knife_world(q, base_T, T_G_knife)
        self.q_meas = np.asarray(q0, float).copy()
        self.cmd = None

    def step(self, E_cmd, gripper, K_cmd=None, extra=None):
        E_cmd = np.asarray(E_cmd, float)
        self.cmd = E_cmd
        self.arm.q_prev = self.solve_E(self.arm.q_prev, E_cmd)
        self.q_meas = self.q_meas + self.dt / (self.TAU_S + self.dt) * (self.arm.q_prev + self.sag - self.q_meas)
        self.k += 1
        self.K = self._fk(self.q_meas)
        self.log.append({"K": E_cmd @ self.K_in_E, "phase": self.phase, "q": self.arm.q_prev.copy(), "E": E_cmd.copy(),
                         "K_meas": self.K.copy()})
        return self.K


#: the steady joint offset of the lag control [rad, hand]: the shoulder and the elbow 0.08 rad each (7 mm median at the knife on seed 0)
SAG_RAD = (0.0, -0.08, 0.08, 0.0, 0.0, 0.0, 0.0)


def lag_control(tmp, seeds=(0, 1, 2), measured_start=False, exact_reference=True, sag_rad=SAG_RAD):
    """The dice of each seed on a LagRun: the commanded hand's step (mm), the commanded joints' speed (rad/s), the measured knife's lag
    (mm), and, with ``exact_reference``, the command sequence against the same dice on an exact FakeRun (a unit planned from the command
    makes commands that do not depend on the lag). ``measured_start`` plans each unit from the measured knife (df108ef's planner): the
    negative control."""
    import elrobot_onearm as EO
    import elrobot_path as PL
    import elrobot_zcap as ZC
    import tofu_og_cut as T

    ref = np.load(REFERENCE, allow_pickle=False)
    main = run_main(Path(tmp))
    gen, args, seen = main["generator_module"], main["args"], main["seen"]
    base = EO.load_base(BASE_JSON)
    base_T = EO.base_pose(base["pos_m"], base["yaw_rad"])
    T_G_knife = EO.load_knife_mount_pinned()["T"]
    K_in_E = EO.knife_in_tool(T_G_knife)
    cap = float(ref["board_top"]) + float(base["z_cap"]["z_cap_m"])

    def solve(q, E):
        return EO.solve_tool_pose(q, base_T, E)[0]

    counts = tuple(int(v) for v in ref["counts"])
    lo, hi = np.asarray(ref["block_min"]), np.asarray(ref["block_max"])
    spread = counts[0] * float(ref["spine_thickness"])
    real_start = PL.ElRobotPlanner.__dict__["start_pose"]  # the staticmethod itself (a class attribute read unwraps it)
    rec = {"measured_start": measured_start, "tau_s": LagRun.TAU_S}
    for seed in seeds:
        d = gen.draw(seed, args)
        plan = [tuple(float(x) for x in row) for row in ref[f"s{seed}_plan"]]
        W = gen.planar(seen["centre_w"], np.asarray(d["shift_m"]) + np.asarray(ref[f"s{seed}_delta"]), np.radians(d["yaw_deg"])) @ seen["W0"]
        e_u1 = np.array([np.cos(plan[1][0]), np.sin(plan[1][0])])
        out = {}
        for kind in (("lag", "exact") if exact_reference else ("lag",)):
            sets = (particles(lo, hi, float(ref["percentile"])),
                    particles(lo, hi, float(ref["percentile"]), widen_axis=int(np.argmax(np.abs(e_u1))), widen=0.5 * spread))
            sim = FakeSim(sets, counts, float(ref["board_z"]), EO.T2_KNIFE)
            home0 = seen["home0"]
            run = LagRun(base["q_home0"], home0, solve, K_in_E, base_T, T_G_knife, sag_rad) if kind == "lag" else FakeRun(base["q_home0"], home0, solve, K_in_E)
            run.planner = PL.ElRobotPlanner(solve)
            if measured_start and kind == "lag":
                PL.ElRobotPlanner.start_pose = staticmethod(lambda run_, K_in_E_: run_.knife_pose())
            try:
                T.move_knife(run, K_in_E, ZC.start_home(home0, d["start_m"], cap), T.CLOSE, ang_speed=args.approach_ang_speed, settle=0.3,
                             phase="home")
                gen.dice_expert(run, sim, W, K_in_E, counts, plan, args, 1.0 / args.physics_hz, cap=cap, end_lift=base["lift_m"])
            finally:
                PL.ElRobotPlanner.start_pose = real_start
            out[kind] = run.log
        lg = out["lag"]
        E = np.array([e["E"] if "E" in e else e["K"] @ np.linalg.inv(K_in_E) for e in lg])
        q = np.array([e["q"] for e in lg])
        step_mm = 1e3 * np.linalg.norm(np.diff(E[:, :3, 3], axis=0), axis=1)
        speed = np.abs(np.diff(q, axis=0)).max(axis=1) / (1.0 / 120.0)
        lag_mm = 1e3 * np.linalg.norm(np.array([e["K_meas"][:3, 3] - e["K"][:3, 3] for e in lg]), axis=1)
        r = {"steps": int(len(lg)), "cmd_step_mm_max": float(step_mm.max()), "cmd_step_mm_p99": float(np.percentile(step_mm, 99)),
             "cmd_step_max_phase": lg[int(np.argmax(step_mm)) + 1]["phase"], "joint_speed_max_rad_s": float(speed.max()),
             "joint_speed_max_phase": lg[int(np.argmax(speed)) + 1]["phase"], "lag_mm_max": float(lag_mm.max()),
             "lag_mm_median": float(np.median(lag_mm))}
        if exact_reference:
            ex = np.array([e["K"] for e in out["exact"]])
            Kl = np.array([e["K"] for e in lg])
            r["same_commands_as_exact"] = bool(len(ex) == len(Kl) and np.allclose(ex, Kl, atol=1e-12, rtol=0))
            r["exact_cmd_step_mm_max"] = float(1e3 * np.linalg.norm(np.diff(ex[:, :3, 3], axis=0), axis=1).max())
            r["n_exact"] = int(len(ex))
        rec[f"seed_{seed}"] = r
    return rec


def rot_deg(A, B):
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1.0) / 2.0
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def set_distance(a, b):
    """The poses as two sets: the farthest any pose of one is from the nearest of the other (position m, and that pair's angle deg),
    both ways. The order and the number of steps (holds, retiming) do not count here; the places the knife goes do."""
    pa, pb = a[:, :3, 3], b[:, :3, 3]
    out = {}
    for name, (x, y, X, Y) in (("runner_to_reference", (pa, pb, a, b)), ("reference_to_runner", (pb, pa, b, a))):
        d = np.linalg.norm(x[:, None, :] - y[None, :, :], axis=2)
        j = d.argmin(axis=1)
        i = int(d[np.arange(len(x)), j].argmax())
        out[name] = {"pos_max_m": float(d[i, j[i]]), "at": i, "ang_deg_there": rot_deg(X[i], Y[j[i]])}
    return out


def compare(a, b):
    """Pose by pose when the counts agree; always the two sets' distance (set_distance)."""
    a, b = np.asarray(a), np.asarray(b)
    out = {"n": [int(len(a)), int(len(b))], "same_count": len(a) == len(b), "sets": set_distance(a, b)}
    if len(a) == len(b):
        pos = np.linalg.norm(a[:, :3, 3] - b[:, :3, 3], axis=1)
        ang = np.array([rot_deg(x, y) for x, y in zip(a, b)])
        out.update(pos_max_m=float(pos.max()), ang_max_deg=float(ang.max()),
                   first_pos_diff_over_1um=int(np.argmax(pos > 1e-6)) if (pos > 1e-6).any() else None)
    else:  # the common start: where the two first part
        n = min(len(a), len(b))
        pos = np.linalg.norm(a[:n, :3, 3] - b[:n, :3, 3], axis=1)
        out["same_until"] = int(np.argmax(pos > 1e-9)) if (pos > 1e-9).any() else n
    return out


def cut_ranges(phases):
    """The runner's cuts as index ranges: from a cut's "hover" to the end of its "after" (dice_path_v8's cut range: hover to after)."""
    out, start = [], None
    for i, p in enumerate(phases):
        if p == "hover" and start is None:
            start = i
        if start is not None and p == "after" and (i + 1 == len(phases) or phases[i + 1] != "after"):
            out.append([start, i + 1])
            start = None
    return out


def control(tmp, seeds=(0, 1, 2), dump=None):
    """The record: part 1 (the frames, home0, the cap) and part 2 per seed (the knife path). ``dump`` (a dict) receives each seed's
    commanded knife poses, joints, phases and cut ranges (all but the end lift), for the rule's own checks in the tools' process."""
    import elrobot_onearm as EO
    import elrobot_path as PL
    import elrobot_zcap as ZC
    import tofu_og_cut as T

    ref = np.load(REFERENCE, allow_pickle=False)
    main = run_main(Path(tmp))
    gen, args, seen = main["generator_module"], main["args"], main["seen"]
    rec = {"reference": str(REFERENCE), "base_json": str(BASE_JSON), "rule": str(RULE),
           "base_json_md5_in_reference": str(ref["base_json_md5"]), "base_json_md5_now": ZC.md5_of(BASE_JSON)}
    rec["main"] = {"tofu_spot_d": seen["d"].tolist(),
                   "W0_max_abs_diff": float(np.abs(seen["W0"] - ref["W0"]).max()),
                   "centre_w_max_abs_diff": float(np.abs(seen["centre_w"] - ref["centre_w"]).max()),
                   "home0_pos_diff_m": float(np.linalg.norm(seen["home0"][:3, 3] - ref["home0"][:3, 3])),
                   "home0_ang_diff_deg": rot_deg(seen["home0"], ref["home0"]),
                   "home0_z_above_board_m": float(seen["home0"][2, 3] - ref["board_top"]),
                   "cap_above_board_m": float(ref["cap"] - ref["board_top"])}
    base = EO.load_base(BASE_JSON)
    base_T = EO.base_pose(base["pos_m"], base["yaw_rad"])
    K_in_E = EO.knife_in_tool(EO.load_knife_mount_pinned()["T"])
    cap = float(ref["board_top"]) + float(base["z_cap"]["z_cap_m"])
    rec["main"]["cap_diff_m"] = abs(cap - float(ref["cap"]))

    def solve(q, E):
        return EO.solve_tool_pose(q, base_T, E)[0]

    counts = tuple(int(v) for v in ref["counts"])
    lo, hi = np.asarray(ref["block_min"]), np.asarray(ref["block_max"])
    spread = counts[0] * float(ref["spine_thickness"])
    for seed in seeds:
        d = gen.draw(seed, args)
        plan = [tuple(float(x) for x in row) for row in ref[f"s{seed}_plan"]]
        delta = np.asarray(ref[f"s{seed}_delta"])
        W = gen.planar(seen["centre_w"], np.asarray(d["shift_m"]) + delta, math.radians(d["yaw_deg"])) @ seen["W0"]
        e_u1 = np.array([math.cos(plan[1][0]), math.sin(plan[1][0])])
        sets = (particles(lo, hi, float(ref["percentile"])),
                particles(lo, hi, float(ref["percentile"]), widen_axis=int(np.argmax(np.abs(e_u1))), widen=0.5 * spread))
        sim = FakeSim(sets, counts, float(ref["board_z"]), EO.T2_KNIFE)
        home0 = seen["home0"]
        run = FakeRun(base["q_home0"], home0, solve, K_in_E)
        run.planner = PL.ElRobotPlanner(solve)
        home = ZC.start_home(home0, d["start_m"], cap)  # main's waypoint 2 (main calls the same function)
        T.move_knife(run, K_in_E, home, T.CLOSE, ang_speed=args.approach_ang_speed, settle=0.3, phase="home")
        n_before_end = None
        real_move = T.move_knife

        def mark_end(*a, **k):  # the end lift is dice_expert's last move_knife: note where it starts
            nonlocal n_before_end
            if k.get("phase") == "lift" and run.planner.skip_next_move:
                n_before_end = len(run.log)
            return real_move(*a, **k)

        T.move_knife = mark_end
        try:
            out = gen.dice_expert(run, sim, W, K_in_E, counts, plan, args, 1.0 / args.physics_hz, cap=cap,  # main's lead: 1 / hz
                                  end_lift=base["lift_m"])
        finally:
            T.move_knife = real_move
        Ks = np.array([e["K"] for e in run.log])
        if dump is not None:
            ph = [e["phase"] for e in run.log[:n_before_end]]
            dump[f"s{seed}_K"] = Ks[:n_before_end]
            dump[f"s{seed}_q"] = np.array([e["q"] for e in run.log[:n_before_end]])
            dump[f"s{seed}_phases"] = np.array(ph)
            dump[f"s{seed}_cuts"] = np.array(cut_ranges(ph))
            dump[f"s{seed}_W"] = W
        guard = ZC.CapGuard(cap, float(ref["board_top"]))
        for e in run.log:
            guard.track(float(e["K"][2, 3]), e["phase"])
        turns = [r for r in run.planner.records if r["phase"] == "turn"]
        rec[f"seed_{seed}"] = {
            "draw_same": bool(np.allclose(d["shift_m"], ref[f"s{seed}_shift"], atol=0) and d["yaw_deg"] == float(ref[f"s{seed}_yaw_deg"])
                              and np.allclose(d["start_m"], ref[f"s{seed}_start_m"], atol=0)),
            "W_max_abs_diff": float(np.abs(W - ref[f"s{seed}_W"]).max()),
            "path": compare(Ks[:n_before_end], ref[f"s{seed}_rt_poses"]),
            "end_lift": compare(Ks[n_before_end:], ref[f"s{seed}_end_poses"]),
            "guard": guard.record(),
            "turns_runner": [{"candidate": t["candidate"], "lift_turn_m": t["lift_turn_m"]} for t in turns],
            "turns_reference": [{"candidate": t["alternative"], "lift_turn_m": t["lift_turn_m"]}
                                for t in json.loads(str(ref[f"s{seed}_turns"]))],
            "strokes": len(out["strokes"])}
    return rec


if __name__ == "__main__":
    import tempfile

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None  # read before main() runs: the harness sets sys.argv for the generator
    dump_to = Path(sys.argv[2]) if len(sys.argv) > 2 else None  # the runner's paths (npz) for the tools' checks
    dumped = {}
    with tempfile.TemporaryDirectory() as tmp:
        result = control(tmp, dump=dumped)
    text = json.dumps(result, indent=1)
    if target is not None:
        target.write_text(text)
    if dump_to is not None:
        np.savez(dump_to, **dumped)
    print(text)
