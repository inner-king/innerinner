# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Task D multi-vegetable stage 2 r1 (GATES_multiveg_stage2_r1_ko.md 6538bcf8): one vegetable's stage-1 piece cut by
ep_v2_s0's measured knife path in the MPM solver alone.

Same as proto_r1/replay_particles_r1.py (436e58b tree, KnifeCoupling settle 0.15 s linger 1.0 s, knife from the
measured joints through elrobot_onearm.solver_knife_world, ticks at the nearest physics step) except the food:
  - the piece (piece_<tag>.ply) is laid down: its principal axes (largest first) on x, y, z; x so the cap is at +x,
    z so the centre of mass is below the box centre, y right-handed; the box frame starts at its lower corner;
  - the solver gets that box size, the piece's inside test and the vegetable's material preset;
  - the world map puts the new box's (-x face, y middle, bottom) point on the original block's same point, same yaw.
Refuses to run when the laid piece misses the feasibility rule (z <= 52.7 mm, x >= 45 mm, y <= 100 mm).
usage: python -I replay_mv_r1.py <tag> <out.npz> --device cuda
"""
import os
import sys
_DEVICE = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
if _DEVICE == "cpu":
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse, ast, json, math, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PROTO = HERE.parent
WT = Path(__file__).resolve().parents[4]  # this repository (the runs used the 436e58b tree)
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts" / "cutting"))

import warp as wp  # noqa: E402
wp.config.quiet = True
wp.init()
import trimesh  # noqa: E402
from simfoundry.cutting.materials import PRESETS  # noqa: E402
from simfoundry.cutting.mpm import MPMCuttingSim, SimConfig  # noqa: E402
from simfoundry.cutting.cosim import KnifeCoupling, matrix_to_quat_xyzw  # noqa: E402
from simfoundry.cutting import food_albedo as FA  # noqa: E402
import elrobot_knife as EK  # noqa: E402
import elrobot_onearm as EO  # noqa: E402

MATERIAL = {"carrot": "carrot", "cucumber_sup": "cucumber", "ctrl": "cucumber", "tofu": "firm_tofu", "zucchini": "zucchini",
            "onion_sup": "onion"}
Z_MAX, X_MIN, Y_MAX = 0.0527, 0.045, 0.100


def lay_down(tag):
    piece = trimesh.load(HERE / f"piece_{tag}.ply", force="mesh", process=False)
    info = json.load(open(HERE / f"piece_{tag}.json"))
    s = trimesh.sample.sample_surface_even(piece, 20000, seed=0)[0]
    c = s.mean(0)
    U = np.linalg.svd(s - c, full_matrices=False)[2]
    e1, e3 = U[0].copy(), U[2].copy()
    if (np.asarray(info["plane_origin"]) - c) @ e1 < 0:
        e1 = -e1
    v = piece.vertices - c
    zc = (piece.center_mass - c) @ e3
    zb = 0.5 * ((v @ e3).min() + (v @ e3).max())
    if zc > zb:
        e3 = -e3
    e2 = np.cross(e3, e1)
    Ror = np.stack([e1, e2, e3])
    loc = v @ Ror.T
    lo = loc.min(0)
    local = piece.copy(); local.vertices = loc - lo
    return local, Ror, c, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("out", type=Path)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--steps", type=int, default=None)
    a = ap.parse_args()
    t_wall = time.time()
    epdir = PROTO / "ep_v2_s0"
    setup = json.loads((epdir / "setup.json").read_text())
    args = setup["args"] if isinstance(setup["args"], dict) else ast.literal_eval(setup["args"])
    ep = json.loads((epdir / "ep_00000.json").read_text())
    z = np.load(epdir / "ep_00000.npz")
    ref = np.load(PROTO / "particles_v2_s0_cuda.npz")   # the original replay: its W, block_min, block_size

    local, Ror, c_piece, lo = lay_down(a.tag)
    size = local.extents.copy()
    feas = {"x_m": float(size[0]), "y_m": float(size[1]), "z_m": float(size[2]),
            "ok": bool(size[2] <= Z_MAX and size[0] >= X_MIN and size[1] <= Y_MAX)}
    print("laid", a.tag, json.dumps(feas), flush=True)
    if not feas["ok"]:
        print("INFEASIBLE", a.tag, flush=True)
        sys.exit(3)
    material_name = MATERIAL[a.tag]
    config = SimConfig(dx=args["dx"])
    knife_geom = EK.get(args["knife"])["mpm"]["geometry"]
    sim = MPMCuttingSim(PRESETS[material_name], size, knife=knife_geom, config=config,
                        device=("cuda:0" if a.device == "cuda" else "cpu"), inside=lambda p: local.contains(np.asarray(p, float)))

    Wc = ref["world_from_sim"].astype(float); bmc = ref["block_min_sim"].astype(float); bsc = ref["block_size"].astype(float)
    R = Wc[:3, :3]
    Q = R @ (bmc + np.array([0.0, bsc[1] / 2, 0.0])) + Wc[:3, 3]
    bmin = np.asarray(sim.block_min, float)
    P = bmin + np.array([0.0, size[1] / 2, 0.0])
    W = np.eye(4); W[:3, :3] = R; W[:3, 3] = Q - R @ P
    S = np.linalg.inv(W)

    K_in_E = np.asarray(ep["knife_in_eef"], dtype=float)
    coupling = KnifeCoupling(sim, S, knife_in_link=np.eye(4), settle=0.15, linger=1.0)
    base = EO.load_base(args["robot_base_json"])
    B = EO.base_pose(base["pos_m"], base["yaw_rad"])
    T_G = np.asarray(EO.load_knife_mount_pinned(args["knife"])["T"], dtype=float)
    kil = EK.get(args["knife"])["mpm"]["knife_in_link"]
    assert np.abs(EO.knife_in_tool(T_G, kil) - K_in_E).max() < 1e-9, "the knife mount is not the episode's"
    q = z["step_q"].astype(float)
    cmd = z["cmd_steps"].astype(float)
    st = z["steps"].astype(float)
    t_steps, t_ticks = st[:, 0], z["t"].astype(float)
    dt = 1.0 / float(args["physics_hz"])
    tick_step = [int(np.argmin(np.abs(t_steps - t))) for t in t_ticks]

    n = sim.n_particles
    T_ = len(t_ticks)
    xs = np.full((T_, n, 3), np.nan, np.float32)
    Fs = np.full((T_, n, 3, 3), np.nan, np.float32)
    ps = np.full((T_, n), -1, np.int16)
    ncut = np.zeros(T_, np.int16)
    knife_world = np.zeros((len(cmd), 4, 4), np.float32)
    want = {s_: k for k, s_ in enumerate(tick_step)}
    n_steps = len(cmd) if a.steps is None else min(a.steps, len(cmd))
    t_adv = 0.0; advanced = 0
    print("particles", n, "block", size.round(4).tolist(), "material", material_name, flush=True)
    for i in range(n_steps):
        K = EO.solver_knife_world(q[i], B, T_G, kil)
        knife_world[i] = K
        t0 = time.perf_counter()
        r = coupling.step(dt, K[:3, 3], matrix_to_quat_xyzw(K[:3, :3]))
        t_adv += time.perf_counter() - t0
        advanced += int(r.advanced)
        if i in want:
            k = want[i]
            x = sim.positions()
            xs[k] = (x @ R.T + W[:3, 3]).astype(np.float32)
            F = sim.F.numpy().astype(float)
            Fs[k] = np.einsum("ij,njk,lk->nil", R, F, R).astype(np.float32)
            ps[k] = sim.piece_groups()[sim.pieces()].astype(np.int16)
            ncut[k] = int(sim.n_cuts)
        if i % 100 == 0 or i == n_steps - 1:
            print(f"step {i + 1}/{n_steps} t={t_steps[i]:.3f} advanced={advanced} solver_s={t_adv:.1f} cuts={sim.n_cuts} "
                  f"wall={time.time() - t_wall:.0f}s", flush=True)
    x0 = np.asarray(sim.x0, float)
    albedo_mat = FA.material_albedo(x0, sim.skin, material_name)
    out = dict(t=t_ticks, tick_step=np.asarray(tick_step), x=xs, F_world=Fs, piece=ps, n_cuts_tick=ncut,
               x0_sim=x0.astype(np.float32), x0_world=(x0 @ R.T + W[:3, 3]).astype(np.float32),
               skin=np.asarray(sim.skin).astype(bool), albedo_material=np.asarray(albedo_mat, np.float32),
               world_from_sim=W, block_size=size, block_min_sim=bmin, dx=float(args["dx"]),
               lay_R=Ror, lay_c=c_piece, lay_lo=lo, tag=a.tag, material=material_name,
               knife_world=knife_world[:n_steps], steps_run=n_steps, steps_advanced=advanced, solver_dt=float(sim.dt),
               n_cuts=int(sim.n_cuts), device=a.device, coupling_log=json.dumps(coupling.log), feasibility=json.dumps(feas))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, **out)
    print(json.dumps({"out": str(a.out), "tag": a.tag, "n": n, "ticks": T_, "steps_run": n_steps, "advanced": advanced,
                      "solver_s": round(t_adv, 1), "wall_s": round(time.time() - t_wall, 1), "cuts": int(sim.n_cuts),
                      "coupling_log": coupling.log}), flush=True)
    print("REPLAY DONE", a.tag, flush=True)


if __name__ == "__main__":
    main()
