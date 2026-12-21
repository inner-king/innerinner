#!/usr/bin/env python3
"""E1 blind replay (teammate, 2026-12-17; EXP_PLAN_team_r1): the file work of blind_run_r3.sh. No GPU, no simulator.
r3: RULE_E1_r2 runs E1 and E0 on <server>, which does not hold the policy runs: argcheck and e0_args read the copies in ref/ (written by refs on <server>, sha256 in
ref/SHA256.json); every summed episode names its server; the rule itself is unchanged.

  refs               ref/<cond>_policy.json, ref/<cond>_demo.json, ref/e0_p3.json: byte copies of the setup.json files the argument checks compare with

  prepare            conditions.json, args/<cond>.txt (the recorded demonstrations' own arguments), meta/<cond>.json (the policy's joint-state meta,
                     rebuilt from the policy run's setup.json and refused unless its sha256 is the recorded one)
  tokens COND KIND   KIND = demo | policy: one argument per line (without --seeds, --out, --policy-port, --nominal)
  argcheck COND DIR KIND   DIR/setup.json args against the policy run's own (KIND control | blind) or the demonstrations' own (KIND demo): only the
                     named keys may differ; also the runner commit, dirty False, and --nominal as KIND wants
  demo COND DIR      the nominal demonstration is accepted (demo_selection.judge) and fits E_s: prints its npz
  control COND DIR   the three self-replays: PASS when at least 2 of 3 succeed
  served COND DIR LOG   the replay log: every episode fed from this demo, tick counts = E_s * 10
  summary OUT        every blind episode judged as the policy's (elrobot_eval_summary.episode_row), counted a second time from the raw json,
                     paired with the policies by seed (exact McNemar)
  followcheck COND DIR [e1|e0]   each replayed episode against its demonstration: the knife in the hand, and every stroke's depth (exit 3: not a replay of the path)
  e0_*               the same steps for E0 (Franka single cut, scene 나, the runner's --mode blind, P3's evaluation arguments, eval_summary's basic)
  policycheck        the same judge on the stored policy runs reproduces their published counts (positive control of the judge)
"""
import glob, hashlib, json, math, os, sys
from pathlib import Path

X = Path(__file__).resolve().parent
T10 = "<DATA>/simfoundry_train_20261210/"
V = "<LOGS_OVERFLOW>/remote_collect_20261211/"
FM = "<LOGS>/onearm_dice_policy/food_matrix_r1/evals/"
OD = "<LOGS>/onearm_dice_policy/"
REC = OD + "bg_diversity_team/out_recount/"
WRIST, VEG = "<REPO>", "<REPO>"
PRESETS = "<REPO>"
C9, CB2 = "9bcf90f3eeca081b3598c704a51020029b23ec1b", "b27d56a2e6be4be76fe8a23faee5d5f48e3accd8"
MAT = "v5b_visual_realistic_stainless_white_painted"
COND = {
    "tofu_mesh": dict(tree=WRIST, commit=C9, b=0, bg="kitchen_mesh", demo_log=T10 + f"demos/demo_9bcf90f_kitchen_mesh_v5b_visual_mat_realwrist_r1/chunk_00000.log", path="tofu_mesh",
                      policies={"act_seed0": (T10 + f"evals_collect/tofu_seed0_9bcf90f/eval_9bcf90f_kitchen_mesh_{MAT}_0c4b85af", 13), "act_seed1": (T10 + f"evals_collect/tofu_seed1_9bcf90f/eval_9bcf90f_kitchen_mesh_{MAT}_ef881560", None)}),
    "tofu_p1": dict(tree=WRIST, commit=C9, b=1, bg="kitchen_p1", demo_log=T10 + f"demos/demo_9bcf90f_kitchen_p1_v5b_visual_mat_realwrist_r1/chunk_01003.log", path="tofu_mesh",
                    policies={"act_seed0": (T10 + f"evals_collect/tofu_seed0_9bcf90f/eval_9bcf90f_kitchen_p1_{MAT}_0c4b85af", 9), "act_seed1": (T10 + f"evals_collect/tofu_seed1_9bcf90f/eval_9bcf90f_kitchen_p1_{MAT}_ef881560", None)}),
    "luncheon": dict(tree=PRESETS, commit=CB2, b=0, bg="kitchen_mesh", args_file=OD + "food_matrix_r1/args/foodmatrix_args_luncheon_jiwoo_r1.txt", path="luncheon",
                     policies={"act_v1": (V + "<server>/" + FM + "luncheon_jiwoo/eval_b27d56a_kitchen_mesh_v5b_visual_luncheon_jiwoo_92d4b7e5", 13)}),
    "box": dict(tree=VEG, commit=C9, b=0, bg="kitchen_mesh", args_file=OD + "veg_pilot_r1/veg_args_kitchen_mesh_r1.txt", path="box",
                policies={"act_v1": (T10 + "evals_collect/veg_box_standin_9bcf90f", 7)}),
    "zucchini": dict(tree=VEG, commit=C9, b=0, bg="kitchen_mesh", args_file=OD + "veg_cucumber_mesh_r1/vegmesh_args_R_recon_cucumber_end60_r1.txt", path="zucchini",
                     policies={"act_v1": (V + "<server>/" + FM + "cucumber_recon_end60/eval_9bcf90f_kitchen_mesh_v5b_visual_cucumber_recon_end60_fed2ad14", 16)}),
}
FREE_POLICY = {"out", "policy_port", "seeds", "joint_state_meta", "nominal"}  # joint_state_meta: another path, the same sha256 (checked)
FREE_DEMO = {"out", "seeds", "nominal"}


def die(msg):
    print("REFUSED:", msg); sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def setups(run):
    s = sorted(glob.glob(run + "/**/chunk_*/setup.json", recursive=True))
    return s or die(f"no setup.json under {run}")


def episodes(run):
    return {int(Path(p).stem[3:]): p for p in glob.glob(run + "/**/ep_*.json", recursive=True) if Path(p).stem[3:].isdigit()}


def server_of(p):
    """The server of a chunk, from <chunk>.server.json, which the run script writes before the runner starts (the runner records no host)."""
    return json.loads(Path(str(Path(p).resolve().parent) + ".server.json").read_text())["server"]


def badjson(d):
    """After a stop from outside: the episode records that do not parse (cut off while written), one per line."""
    for p in sorted(Path(d).glob("ep_*.json")):
        try: json.loads(p.read_text())
        except ValueError: print(p)


def conds():
    return json.loads((X / "conditions.json").read_text())


def demo_tokens(c):
    if "args_file" in c:
        t = [l.rstrip("\n") for l in open(c["args_file"]) if l.strip()]
    else:
        import ast
        line = next(l for l in open(c["demo_log"], errors="replace") if l.startswith("Passing the following args"))
        t = ast.literal_eval(line.split(":", 1)[1].strip())
        t = t[:t.index("--portable-root")]  # from there on the options are Kit's, added at launch
        for f, k in (("--seeds", 3), ("--out", 2)):
            i = t.index(f); del t[i:i + k]
    for f in ("--seeds", "--out", "--nominal", "--policy-port", "--episode-s"):
        if f in t: die(f"{f} in the demonstration arguments")
    if any(any(ch.isspace() for ch in a) for a in t): die("whitespace in an argument")
    return t


def prepare():
    doc = {}
    for k, c in COND.items():
        t = demo_tokens(c)
        if t[t.index("--mode") + 1] != "dice" or t[t.index("--background") + 1] != c["bg"]: die(f"{k}: mode or background")
        (X / "args" / f"{k}.txt").write_text("\n".join(t) + "\n")
        ref = json.load(open(setups(c["policies"][next(iter(c["policies"]))][0])[0]))
        m = dict(ref["joint_policy"]["state_meta"]); want = m.pop("sha256"); m.pop("path")
        mp = X / "meta" / f"{k}.json"; mp.write_text(json.dumps(m, indent=1) + "\n")
        if sha(mp) != want: die(f"{k}: the rebuilt meta is not the recorded one")
        for n, (run, _) in c["policies"].items():
            if len(episodes(run)) != 20: die(f"{k} {n}: {len(episodes(run))} episodes")
        doc[k] = dict(tree=c["tree"], commit=c["commit"], b=c["b"], bg=c["bg"], path=c["path"], E_s=ref["args"]["episode_s"], first_seed=1000 * c["b"] + 900, meta=str(mp), meta_sha256=want,
                      policies={n: r for n, (r, _) in c["policies"].items()}, args_sha256=sha(X / "args" / f"{k}.txt"))
    (X / "conditions.json").write_text(json.dumps(doc, indent=1) + "\n"); print(json.dumps({k: (v["E_s"], v["first_seed"]) for k, v in doc.items()}))


def tokens(k, kind):
    c = conds()[k]; t = (X / "args" / f"{k}.txt").read_text().split("\n")[:-1]
    if kind == "policy":
        for f in ("--mode", "--dice-board-gap-mm"):
            i = t.index(f); del t[i:i + 2]
        t = ["--mode", "policy", "--dice-eval", "--action-mode", "joint", "--joint-state-meta", c["meta"], "--episode-s", str(c["E_s"])] + t
    print("\n".join(t))


def ref_source(k, kind):
    if kind == "policy": return setups(next(iter(conds()[k]["policies"].values())))[0]
    if "demo_log" in COND[k]: return str(Path(COND[k]["demo_log"]).with_suffix("")) + "/setup.json"
    g = {"luncheon": T10 + "food_runs/luncheon_jiwoo/*/*/setup.json", "zucchini": T10 + "food_runs/cucumber_recon_end60/*/*/setup.json", "box": T10 + "veg_box_standin_runs/*/demo_box*/setup.json"}[k]
    return sorted(glob.glob(g))[0]


def refs():
    import tarfile
    (X / "ref").mkdir(); rec = {}
    for k in COND:
        for kind in ("policy", "demo"):
            src = ref_source(k, kind); n = f"{k}_{kind}.json"; (X / "ref" / n).write_bytes(Path(src).read_bytes()); rec[n] = dict(source=src, sha256=sha(X / "ref" / n))
    tar, m = "<LOGS>/cleanup_2026-12-03/records_team_evals_lidar.tar", "evals_lidar/p3n10_image_s0_1000/setup.json"
    with tarfile.open(tar) as t: (X / "ref" / "e0_p3.json").write_bytes(t.extractfile(m).read())
    rec["e0_p3.json"] = dict(source=f"{tar}:{m}", sha256=sha(X / "ref" / "e0_p3.json")); (X / "ref" / "SHA256.json").write_text(json.dumps(rec, indent=1) + "\n"); print(len(rec), "reference files")


def ref_doc(n):
    rec = json.loads((X / "ref" / "SHA256.json").read_text())[n]
    return json.loads((X / "ref" / n).read_text()) if sha(X / "ref" / n) == rec["sha256"] else die(f"ref/{n} is not the recorded file")


def argcheck(k, d, kind):
    c = conds()[k]; s = json.load(open(Path(d) / "setup.json")); a = s["args"]
    ref, free = (f"{k}_demo.json", FREE_DEMO) if kind == "demo" else (f"{k}_policy.json", FREE_POLICY)
    r = ref_doc(ref); b = r["args"]
    diff = {x: (a.get(x), b.get(x)) for x in set(a) | set(b) if a.get(x) != b.get(x) and x not in free}
    if diff: die(f"{k} {kind}: args differ from {ref}: {diff}")
    if bool(a.get("nominal")) != (kind != "blind"): die(f"nominal {a.get('nominal')} for {kind}")
    if kind != "demo" and s["joint_policy"]["state_meta"]["sha256"] != c["meta_sha256"]: die("meta sha256")
    if s["runner"].get("commit") != c["commit"] or s["runner"].get("dirty") is not False: die(f"runner {s['runner']}")
    for x in ("block_size", "robot_pos", "dx"):
        if s.get(x) != r.get(x): die(f"{x}: {s.get(x)} vs {r.get(x)}")
    print(f"ARGS OK {k} {kind} vs {ref}")


def policy_modules(tree):
    p = tree + "/scripts/cutting/policy"; sys.path[:0] = [p, str(Path(p).parent)]


def ep_npz(d):
    e = sorted(Path(d).glob("ep_[0-9][0-9][0-9][0-9][0-9].npz"))
    return e[0] if len(e) == 1 else die(f"{d}: {len(e)} npz")


def demo(k, d):
    import numpy as np
    c = conds()[k]; policy_modules(c["tree"]); import demo_selection as DS
    recs = DS.collect([Path(d)], c["b"])
    if len(recs) != 1: die(f"{len(recs)} records")
    row = DS.judge(next(iter(recs.values())))
    if row["state"] != "accepted": die(f"the nominal demonstration is not accepted: {row['state']}: {row['reason']}")
    e = ep_npz(d); n = len(np.load(e)["joint_cmd"]); dr = json.load(open(e.with_suffix(".json")))["draw"]
    if dr["shift_m"] != [0, 0] or dr["yaw_deg"] != 0 or dr["start_m"] != [0, 0, 0]: die(f"not the nominal layout: {dr}")
    if 0.1 * n > c["E_s"]: die(f"demo {0.1 * n} s is longer than E_s {c['E_s']}")
    print(e)


def rows_of(tree, eps):
    """{seed: (judge row, second count from the raw json)}"""
    policy_modules(tree); import elrobot_eval_summary as ES
    out = {}
    for s, p in sorted(eps.items()):
        j = json.load(open(p)); o = j["outcome"]; r = ES.episode_row(p, json.load(open(Path(p).parent / "setup.json")))
        dz = o.get("dice") or {}; sp = Path(p).parent / f"safety_{Path(p).name}"
        basic = bool(dz) and dz.get("n_cuts") == dz.get("planned_cuts") and len(dz.get("cut_complete") or []) == dz["planned_cuts"] and all(dz["cut_complete"]) \
            and dz.get("pieces_over_tenth", 0) >= 0.9 * dz["expected_pieces"]
        safe = sp.is_file() and json.load(open(sp)).get("safety_contact") is False
        out[s] = (r, bool(basic and o.get("held") is True and o.get("sim_blown") is False and safe))
        if out[s][0]["success"] != out[s][1]: die(f"{p}: judge {r['success']} and raw count {out[s][1]} disagree")
    return out


GRIP_TOL = {"e1": (0.01, 0.01), "e0": (4.0, 1.0)}  # knife in the hand against the demonstration's [mm, deg]. e1: the ElRobot's knife hangs on a fixed joint
# (160 policy episodes: 0). e0: the Franka grasps anew each episode (230 P3 episodes: up to 2.7 mm, 0.32 deg; the October fault was 30 deg)
DRIFT_TOL = (2.0, 2.0)  # e1: the measured play of the knife joint [mm, deg] (policy episodes: up to 0.41 mm, 0.86 deg)
N_COMPARISONS = 5  # RULE_E1_r1 section 6, also when a stopped food leaves fewer
SHALLOW_MM = 3.0  # a stroke whose lowest edge is this much above the demonstration's own stroke (elrobot_eval_summary.SHALLOW_MM)
STUCK_MM = 5.0  # validity: the median episode's worst stroke is more than this above the demonstration's: the knife does not follow the path


def path_of(k):
    return (X / "paths" / f"{k if k == 'e0' else conds()[k]['path']}.txt").read_text().split()[0]


def strokes_of(npz):
    """[(first, last physics step)] of the demonstration's strokes: the edge within 8 mm of the food's bottom face, gaps of up to 60 steps joined; and the edge's
    height at every step [mm over the food's bottom face of THIS demonstration]."""
    import numpy as np
    with np.load(npz) as z: st, b = z["steps"].astype(float), z["block"].astype(float)
    zmm = 1e3 * st[:, 6]; ix = np.flatnonzero(zmm - 1e3 * (b[2] - b[6] / 2) < 8.0)
    if not len(ix): die(f"{npz}: no stroke")
    return [(int(g[0]), int(g[-1])) for g in np.split(ix, np.flatnonzero(np.diff(ix) > 60) + 1)], zmm


def follow(k, p, fam):
    """One replayed episode against its demonstration: the hand, the knife joint, and per demonstration stroke how much higher the edge stayed [mm] (the replay
    sends the same commands at the same physics step; 12 steps of slack)."""
    import numpy as np
    dn = path_of(k); j = json.load(open(p)); dj = json.load(open(dn[:-4] + ".json")); A, B = (np.array(x["knife_in_eef"], float) for x in (dj, j))
    D = np.linalg.inv(A) @ B; w = [D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]]
    mm, deg = 1e3 * float(np.linalg.norm(D[:3, 3])), math.degrees(math.atan2(np.linalg.norm(w) / 2, (np.trace(D[:3, :3]) - 1) / 2))
    o = j["outcome"]; drift = (float(o.get("mount_drift_max_mm") or 0), float(o.get("mount_drift_max_deg") or 0)) if fam == "e1" else None
    tol = GRIP_TOL[fam]; grip = mm <= tol[0] and deg <= tol[1] and (drift is None or (drift[0] <= DRIFT_TOL[0] and drift[1] <= DRIFT_TOL[1]))
    sg, zd = strokes_of(dn); up = []; low = None
    if Path(p).with_suffix(".npz").is_file():
        with np.load(Path(p).with_suffix(".npz")) as z: st, b = z["steps"].astype(float), z["block"].astype(float)
        zr = 1e3 * st[:, 6]; low = round(float(np.nanmin(zr) - 1e3 * (b[2] - b[6] / 2)), 2)
        for a, e in sg:
            w = zr[max(0, a - 12):e + 13]; up.append(round(float(np.nanmin(w) - np.nanmin(zd[a:e + 1])), 2) if np.isfinite(w).any() else None)
    worst = max((u if u is not None else 999.0 for u in up), default=999.0)
    return dict(order=j.get("order_in_process"), grip_mm=round(mm, 3), grip_deg=round(deg, 3), drift=drift, grip_ok=bool(grip), lowest_edge_mm=low, stroke_above_demo_mm=up,
                worst_above_demo_mm=worst, depth_ok=worst <= SHALLOW_MM)


def followcheck(k, d, fam="e1"):
    """After every chunk: exit 3 when the run is not a replay of the path (the hand differs in an episode, or the median worst stroke is STUCK_MM too high)."""
    f = {s: follow(k, p, fam) for s, p in sorted(episodes(d).items())}; w = sorted(x["worst_above_demo_mm"] for x in f.values()); med = w[len(w) // 2] if w else 999.0
    bad = [s for s, x in f.items() if not x["grip_ok"]]
    print("FOLLOW", "OK" if not bad and med <= STUCK_MM else "INVALID", k, f"hand differs {bad}; worst stroke above the demonstration's: median {med} max {w[-1] if w else None} mm; lowest edge",
          [x["lowest_edge_mm"] for x in f.values()])
    sys.exit(0 if not bad and med <= STUCK_MM else 3)


def gate(name, ok, f):
    """PASS: at least 2 of 3 succeed, one of them not the process's first, every hand and every stroke depth as the demonstration's."""
    n = sum(ok.values()); later = sum(v for s, v in ok.items() if f[s]["order"] not in (0, None)); firsts = [s for s in f if f[s]["order"] == 0]
    good = n >= 2 and later >= 1 and len(firsts) == 1 and all(x["grip_ok"] and x["depth_ok"] for x in f.values())
    print("PASS" if good else "FAIL", f"{name} self-replay {n}/3 (not the first of the process: {later}/2)", json.dumps({s: dict(success=ok[s], **f[s]) for s in f}))
    sys.exit(0 if good else 1)


def control(k, d):
    c = conds()[k]; eps = episodes(d)
    if len(eps) != 3: die(f"{len(eps)} episodes")
    rw = rows_of(c["tree"], eps); gate(k, {s: r["success"] for s, (r, _) in rw.items()}, {s: follow(k, p, "e1") for s, p in sorted(eps.items())})


# ---------------------------------------------------------------- E0: the Franka's single cut, scene (나), the runner's own blind mode
E0_TREE, E0_COMMIT = "<LOGS>/twoarm/t2_v0/tree_ffa310e_control", "ffa310e"
R3 = "<LOGS>/tofu_policy/"


def e0_tokens():
    """eval_lidar.sh's / eval_d1.sh's scene arguments (the P3 evaluation's, checked by e0_args)."""
    print("\n".join(["--dx", "4.0e-3", "--robot-standoff", "0.60", "--robot-side", "stage14", "--food-on-board", "--level-board", "--food-height", "0.03", "--fit-support", "tray", "--clear",
                     "--scene", R3 + "scenes/lidar_kitchen_full_lidar", "--photo", R3 + "scenes/kitchen_full_f20293.png"]))


def e0_args(d, kind):
    r = ref_doc("e0_p3.json"); s = json.load(open(Path(d) / "setup.json")); a, b = s["args"], r["args"]
    free = {"out", "policy_port", "seeds", "nominal", "mode", "blind_from", "action_mode", "support_meta", "episode_s"}
    diff = {x: (a.get(x), b.get(x)) for x in set(a) | set(b) if a.get(x) != b.get(x) and x not in free}
    if diff or s["block_size"] != r["block_size"] or s["robot_pos"] != r["robot_pos"]: die(f"e0 {kind}: {diff} {s['block_size']} {s['robot_pos']} {r['robot_pos']}")
    if a["mode"] != ("expert" if kind == "demo" else "blind") or bool(a["nominal"]) != (kind != "blind"): die(f"e0 {kind}: mode {a['mode']} nominal {a['nominal']}")
    if kind != "demo" and a["blind_from"] != path_of("e0"): die(f"blind_from {a['blind_from']}")
    print(f"ARGS OK e0 {kind}")


def e0_rows(eps):
    os.environ["IGNORE_DIG"] = "1"; sys.path.insert(0, E0_TREE + "/scripts/cutting/policy"); import eval_summary as S
    out = {}
    for s, p in sorted(eps.items()):
        o = json.load(open(p))["outcome"]; raw = o.get("cut_complete") is True and o.get("connected_pieces", 0) >= 2 and o.get("second_piece_frac", 0) >= 0.2
        if not Path(p).with_suffix(".npz").is_file(): out[s] = dict(success=False, kinds=["no_record"], second_piece_frac=None); continue
        r = S.score(Path(p))
        if r["basic"] != bool(raw): die(f"{p}: the two counts differ")
        out[s] = dict(success=r["basic"], kinds=r["kinds"], second_piece_frac=o.get("second_piece_frac"), fmax=round(r["fmax"], 3))
    return out


def e0_demo(d):
    """Two nominal demonstrations in one process; the path is the SECOND (not the process's first), both must succeed and hold the knife alike."""
    import numpy as np
    eps = episodes(d); rw = e0_rows(eps)
    if sorted(eps) != [998, 999] or not all(r["success"] for r in rw.values()): die(f"e0 demo: {rw}")
    js = {s: json.load(open(p)) for s, p in eps.items()}
    if js[999].get("order_in_process") != 1 or js[999]["draw"]["shift_m"] != [0, 0] or js[999]["draw"]["yaw_deg"] != 0: die("e0 demo: order or draw")
    print(Path(eps[999]).with_suffix(".npz"))


def e0_control(d):
    eps = episodes(d)
    if len(eps) != 3: die(f"{len(eps)} episodes")
    gate("e0", {s: r["success"] for s, r in e0_rows(eps).items()}, {s: follow("e0", p, "e0") for s, p in sorted(eps.items())})


def served(k, d, log):
    c = conds()[k]; doc = json.load(open(log)); n = len(episodes(d)); want = int(round(c["E_s"] * 10)); ep = doc["episodes"]
    src = (X / "paths" / f"{c['path']}.txt").read_text().split()
    if doc["episode"] != src[0] or doc["episode_sha256"] != src[1]: die(f"served {doc['episode']}, not the chosen path")
    blown = sum(json.load(open(p))["outcome"].get("sim_blown") is not False for p in episodes(d).values())
    if len(ep) != n or sum(e["ticks_served"] != want for e in ep) > blown: die(f"{len(ep)} served episodes of {n}, ticks {[e['ticks_served'] for e in ep]} (want {want}, blown {blown})")
    print(f"SERVED OK {n} episodes of {want} ticks; tick-0 joint difference max {max(max(e['tick0_abs_diff_rad']) for e in ep):.4f} rad")


def mcnemar(a, b):
    """a, b: {seed: bool}. (both, a only, b only, neither, exact two-sided p)"""
    if set(a) != set(b): die("the seeds do not pair")
    n11, n10, n01 = (sum(a[s] and b[s] for s in a), sum(a[s] and not b[s] for s in a), sum(b[s] and not a[s] for s in a))
    m = n10 + n01; p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, i) for i in range(min(n10, n01) + 1)) / 2 ** m)
    return dict(both=n11, policy_only=n10, blind_only=n01, neither=len(a) - n11 - n10 - n01, p=p)


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; m = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return [round(max(0, (m - h) / d), 4), round((m + h) / d, 4)]


def policy_rows():
    C = conds(); out = {}
    for k, c in C.items():
        for n, run in c["policies"].items():
            out[(k, n)] = rows_of(c["tree"], episodes(run))
    return out


def policycheck():
    for (k, n), rw in policy_rows().items():
        got, want = sum(r["success"] for r, _ in rw.values()), COND[k]["policies"][n][1]
        print(k, n, f"{got}/{len(rw)}", "published", want, "" if want in (None, got) else "MISMATCH")
        if want not in (None, got): sys.exit(1)


def summary(out):
    if Path(out).exists(): die(f"{out} exists")
    C = conds(); P = policy_rows(); doc = {"schema": "e1_blind_replay/v1", "tools_sha256": sha(__file__), "conditions": {}, "comparisons": {}}; B = {}
    for k, c in C.items():
        d = X / "runs" / f"blind_{k}"; stop = X / "stopped" / f"{k}.txt"
        if stop.is_file(): doc["conditions"][k] = {"stopped": stop.read_text().strip()}; continue
        want = range(c["first_seed"], c["first_seed"] + 20); eps = {s: p for s, p in episodes(str(d)).items()} if d.is_dir() else {}
        if set(eps) - set(want): die(f"{k}: seeds outside the range")
        unsafe = [s for s, p in eps.items() if Path(p).with_suffix(".npz").is_file() and not (Path(p).parent / f"safety_{Path(p).name}").is_file()]
        if unsafe: die(f"{k}: no safety record for {unsafe}: run safety_posthoc.py again (CPU), nothing is summed")
        rw = rows_of(c["tree"], eps); B[k] = {s: bool(s in rw and rw[s][0]["success"]) for s in want}; kk = sum(B[k].values())
        doc["conditions"][k] = dict(background=c["bg"], seeds=[want[0], want[-1]], commit=c["commit"], run=str(d.resolve()), path_npz=(X / "paths" / f"{c['path']}.txt").read_text().split(), k=kk, n=20, wilson95=wilson(kk, 20),
            missing=sorted(set(want) - set(rw)), reasons={str(s): r["reason"] for s, (r, _) in rw.items() if r["reason"]},
            episodes=[dict(r, server=server_of(eps[s]), follow=follow(k, eps[s], "e1")) for s, (r, _) in rw.items()])
        e = doc["conditions"][k]["episodes"]; doc["conditions"][k]["servers"] = sorted({x["server"] for x in e}); bad = [x for x in e if not x["success"]]
        doc["conditions"][k]["failures"] = dict(too_high=sum(not x["follow"]["depth_ok"] for x in bad), missed_place=sum(x["follow"]["depth_ok"] for x in bad), no_record=20 - len(e))
    groups = {"tofu": ["tofu_mesh", "tofu_p1"], "luncheon": ["luncheon"], "box": ["box"], "zucchini": ["zucchini"]}
    for g, ks in groups.items():
        if any(k not in B for k in ks): continue
        blind = {s: v for k in ks for s, v in B[k].items()}
        for n in C[ks[0]]["policies"]:
            pol = {s: r["success"] for k in ks for s, (r, _) in P[(k, n)].items()}
            t = mcnemar(pol, blind); kp, kb = sum(pol.values()), sum(blind.values())
            t.update(policy=f"{kp}/{len(pol)}", blind=f"{kb}/{len(blind)}", sentence="A" if t["p"] < 0.05 and kp > kb else "C" if t["p"] < 0.05 else "B"); doc["comparisons"][f"{g} {n}"] = t
    ps = sorted(doc["comparisons"].items(), key=lambda x: x[1]["p"]); run = 0.0
    for i, (n, t) in enumerate(ps): run = max(run, min(1.0, (N_COMPARISONS - i) * t["p"])); t["p_holm"] = run
    Path(out).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for k, c in doc["conditions"].items(): print(k, "failures", c.get("failures"))
    for k, c in doc["conditions"].items(): print(k, c.get("stopped") or f"{c['k']}/{c['n']} {c['wilson95']} missing {c['missing']}")
    for n, t in doc["comparisons"].items(): print(n, t)


def e0_summary(out):
    if Path(out).exists(): die(f"{out} exists")
    d = X / "runs" / "blind_e0"; eps = episodes(str(d)); want = range(1000, 1050)
    if set(eps) - set(want): die("seeds outside the range")
    rw = e0_rows(eps); rows = {s: dict(seed=s, **rw[s], server=server_of(eps[s]), follow=follow("e0", eps[s], "e0"), draw=json.load(open(eps[s]))["draw"], knife_in_eef=json.load(open(eps[s]))["knife_in_eef"]) for s in rw}
    k = sum(r["success"] for r in rows.values()); bad = [r for r in rows.values() if not r["success"]]
    doc = dict(schema="e0_blind_replay/v1", tools_sha256=sha(__file__), seeds=[1000, 1049], k=k, n=50, wilson95=wilson(k, 50), missing=sorted(set(want) - set(rows)), run=str(d.resolve()), path_npz=path_of("e0"),
               commit=E0_COMMIT, servers=sorted({r["server"] for r in rows.values()}), sentence=">=45" if k >= 45 else "<45", without_first=f"{sum(r['success'] for r in rows.values() if r['follow']['order'])}/{sum(1 for r in rows.values() if r['follow']['order'])}",
               failures=dict(too_high=sum(not r["follow"]["depth_ok"] for r in bad), missed_place=sum(r["follow"]["depth_ok"] for r in bad), no_record=50 - len(rows)), episodes=list(rows.values()))
    Path(out).write_text(json.dumps(doc, indent=1) + "\n"); print("e0", {x: doc[x] for x in ("k", "n", "wilson95", "missing", "sentence", "without_first", "failures")})


if __name__ == "__main__":
    f = sys.argv[1]; {"followcheck": followcheck, "e0_tokens": e0_tokens, "e0_args": e0_args, "e0_demo": e0_demo, "e0_control": e0_control, "e0_summary": e0_summary, "prepare": prepare, "refs": refs, "badjson": badjson, "tokens": tokens, "argcheck": argcheck, "demo": demo, "control": control, "served": served, "summary": summary, "policycheck": policycheck}[f](*sys.argv[2:])
