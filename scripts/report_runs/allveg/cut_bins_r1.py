# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""[post-hoc, no verdict reads it] For every cut of every evaluation episode: the food at the cut's plane against how low the edge came, bin by bin.

A bin is one 4 mm column along the edge. The solver calls a cut complete when the crack front is under 2 mm above the board in every bin that has food
within 8 mm of the cut's plane (mpm.py cut_complete, _material_fronts). The front goes down only (a) in bins with food within 2 mm of the plane at the
cut's start ('plane bins'), to about 4 mm under the edge (_crack_reach), or (b) in any bin once the edge is within 3 mm of the board (the pinch).
Here the front is rebuilt from the recorded joints alone (no solver: every push is taken as paid, no tearing), and the recorded final particles say which
bins count. usage: cut_bins_r1.py <veg> <ckpt8> <out.json>
"""
import glob, json, os, sys
from pathlib import Path
import numpy as np
os.environ["CUDA_VISIBLE_DEVICES"] = ""
TREE = Path("<REPO>")
os.chdir(TREE); sys.path[:0] = [str(TREE / p) for p in ("", "tests", "scripts/cutting", "scripts/cutting/policy")]
import simfoundry; assert str(TREE) in simfoundry.__file__
from onearm_generator_harness import Stop, run_to_environment, FakeSolver
import onearm_stub_env as OS
from simfoundry.cutting.mpm import MPMCuttingSim
from simfoundry.cutting.cosim import KnifeCoupling, pose_from_axes
import elrobot_onearm as EO, arm_ik, safety_posthoc as SP

veg, ck, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]).resolve(); assert not out.exists()
argv = Path(f"<LOGS>/onearm_dice_policy/exp_e1v_blind_allveg_r1/args/{veg}.txt").read_text().splitlines() + ["--policy-port", "12345", "--seeds", "900", "1", "--out", "<TMP>/stub_out_cause"]
got = {}
def factory(material, block_size, knife, config, device, inside): got.update(material=material, block_size=block_size, knife=knife, config=config, inside=inside); return FakeSolver(material, block_size, knife, config, device, inside)
def env(configs):
    f = sys._getframe()
    while f and "centre_w" not in f.f_locals: f = f.f_back
    got.update({k: np.array(f.f_locals[k]) for k in ("W0", "centre_w")}, planar=f.f_globals["planar"]); raise Stop()
run_to_environment(OS.GEN, argv, name="cause_bins", environment=env, solver_factory=factory)
sim = MPMCuttingSim(got["material"], got["block_size"], knife=got["knife"], config=got["config"], device="cpu", inside=got["inside"])
shift = np.eye(4); shift[:3, 3] = -sim.block_min; W0 = got["W0"] @ shift
g, dx, x0, zb = sim.knife_geometry, sim.dx, sim.x0, sim.board_z
U = np.linspace(-g.half_length, g.half_length, 801); Eh = g.edge_height(U); slope = np.gradient(Eh, U)
r0 = 0.5 * g.edge_thickness + sim.config.dilation * dx; lead = sim.config.crack_lead * dx; pinch = sim.config.dilation * dx
kin = EO._kin(); rows = []
print(veg, ck, "r0", r0, "lead", lead, "pinch", pinch, "dx", dx, flush=True)
for p in sorted(glob.glob(f"<LOGS>/onearm_dice_policy/allveg_r1/evals/{veg}/*{ck}*/chunk_*/ep_00???.json")):
    p = Path(p); ep = json.loads(p.read_text()); z = np.load(p.with_suffix(".npz")); o = ep["outcome"]; seed = ep["seed"]; inp = SP.run_inputs(p.parent)
    d = ep["draw"]; W = got["planar"](got["centre_w"], d["shift_m"], np.radians(d["yaw_deg"])) @ W0; S = np.linalg.inv(W)
    assert np.abs(W[:3, :3] @ (0.5 * (sim.block_min + sim.block_max)) + W[:3, 3] - z["block"][:3]).max() < 1e-5, p
    KE = np.array(ep["knife_in_eef"]); A = [S @ inp["B"] @ kin.fk(arm_ik._joints(np.asarray(q, float)))[0][arm_ik.GRIPPER_LINK] @ EO.T_G_TOOL @ KE for q in z["step_q"]]
    P = [pose_from_axes(a[:3, 3], a[:3, 0], a[:3, 1], a[:3, 2]) for a in A]
    off = np.array([1e3 * (W[:3, :3] @ g.lowest_edge_point(P[i], 100) + W[:3, 3] - z["steps"][i][[8, 9, 6]])[2] for i in range(0, len(P), 25)]); assert np.abs(off).max() < 0.1, (p, np.abs(off).max())
    cp = KnifeCoupling(sim, S, knife_in_link=np.eye(4)); begins = []
    for i in range(1, len(P)):
        if cp._auto_begin(P[i - 1], P[i]): begins.append(i); cp.armed = False
    # the solver begins the cut with the step's START pose (KnifeTrajectory.linear begins_cut at the step's start)
    xf = (z["final_x_world"] - W[:3, 3]) @ W[:3, :3]
    assert len(begins) == o["n_cuts"], (p, begins, o["n_cuts"])
    for c, b in enumerate(begins):
        q = P[b - 1]; ev = q.axes()[1]; up = np.array([0, 0, 1.0]); ew = up - (up @ ev) * ev; ew /= np.linalg.norm(ew); eu = np.cross(ev, ew); org = np.asarray(q.origin, float)
        k = int(np.argmax(np.abs(eu)))
        if abs(eu[k]) > 1 - 1e-6: s = (eu @ org + sim.bin_umin) / dx; org = org + (((0.5 - s) + 0.5) % 1.0 - 0.5) * dx * eu
        bw = (zb - org[2]) / ew[2]; ub = sim.bin_umin + (np.arange(sim.n_bins) + 0.5) * dx
        e = begins[c + 1] if c + 1 < len(begins) else len(P); emin = np.full(sim.n_bins, np.inf); front = np.full(sim.n_bins, np.inf); gapmin = np.full(sim.n_bins, np.inf)
        r = x0 - org; v, u, w = r @ ev, r @ eu, r @ ew - bw; bi = np.clip(np.floor((u - sim.bin_umin) / dx).astype(int), 0, sim.n_bins - 1)
        plane = np.zeros(sim.n_bins, bool); plane[bi[np.abs(v) < dx / 2]] = True
        bot = np.full(sim.n_bins, np.nan); top = bot.copy()  # food at the plane, at rest: its lowest and highest particle faces above the board
        for j in np.flatnonzero(plane): h = w[(bi == j) & (np.abs(v) < dx / 2)]; bot[j], top[j] = h.min() - dx / 4, h.max() + dx / 4
        for i in range(b, e):
            a = P[i]; au, av, aw = a.axes(); E = np.asarray(a.origin) + U[:, None] * au + Eh[:, None] * aw - org
            if E[:, 2].min() + org[2] > sim.block_max[2] + 0.02: continue
            uu = E @ eu; ww = E @ ew - bw; order = np.argsort(uu); wb = np.interp(ub, uu[order], ww[order], left=np.inf, right=np.inf); ok = np.isfinite(wb)
            t = au[None] + slope[:, None] * aw; sl = np.abs(t @ ew) / np.maximum(np.abs(t @ eu), 1e-6); sb = np.interp(ub, uu[order], sl[order])
            emin = np.minimum(emin, wb); reach = r0 * np.sqrt(1 + sb ** 2) + 0.5 * dx * sb + lead
            front = np.where(ok & plane, np.minimum(front, wb - reach), front); front = np.where(ok & (wb * ew[2] <= pinch), np.minimum(front, -3 * dx), front)
        rf = xf - org; near = np.abs(rf @ ev) < 2 * dx; bf = np.clip(np.floor((rf[near] @ eu - sim.bin_umin) / dx).astype(int), 0, sim.n_bins - 1); used = np.unique(bf)
        topf = np.array([(rf[near] @ ew)[bf == j].max() for j in used]) - bw; ff = front[used]; done = ff < dx / 2
        lig = 0.0 if done.all() else max(0.0, float(np.minimum(ff, topf).max()))
        left = np.clip(np.minimum(front, top) - bot, 0, None)[plane]; blade = np.clip(np.minimum(emin, top) - bot, 0, None)[plane]
        bad = used[~done]
        rows.append(dict(seed=seed, cut=c, basic=o["dice_basic"], rec_complete=o["dice"]["cut_complete"][c], model_complete=bool(done.all()), edge_low_mm=round(1e3 * float(np.nanmin(emin)), 2), clearance_mm=round(o["cut_clearance"][c]["measured_min_mm"], 2),
                         food_bottom_mm=[round(1e3 * float(np.nanmin(bot)), 1), round(1e3 * float(np.nanmax(bot)), 1)] if plane.any() else None, plane_bins=int(plane.sum()), blade_not_reached_mm=round(1e3 * float(np.max(blade, initial=0)), 2), crack_left_mm=round(1e3 * float(np.max(left, initial=0)), 2),
                         bins_counted=len(used), open_bins_no_food_at_plane=int((~plane[bad]).sum()), open_bins_food_at_plane=int(plane[bad].sum()), front_worst_plane_bin_mm=round(1e3 * float(np.max(front[plane], initial=-np.inf)), 2),
                         ligament_model_mm=round(1e3 * lig, 2), ligament_rec_mm=o["ligament_mm"] if c == 0 else None))
        print(json.dumps(rows[-1]), flush=True)
out.write_text(json.dumps(rows, indent=1) + "\n")
