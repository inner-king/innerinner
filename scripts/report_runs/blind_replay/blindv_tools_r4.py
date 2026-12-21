#!/usr/bin/env python3
"""E1V blind replay on three vegetables (teammate, 2026-12-20; RULE_E1V r1 20e78ecd, r2 60384c23, r3 24d15588): the file work of blindv_run_r4.sh. No GPU, no simulator.
A copy of exp_e1_blind_r1/blind_tools_r3.py (88354872). Same functions, judge, tolerances and sentences; changed:
  - the conditions (cucumber, garlic, potato_gap2; runner 436e58b) come from the demonstrations' rows file and the policy evaluation's inputs file, both md5 pinned
  - a policy's cell is one or two part folders of the evaluation chain (eval_allveg_r6.sh), known only once the chain has ended: bind writes policies.json then
  - six comparisons (RULE_E1V section 3); seeds pair over the policy's finished parts, under 10 seeds: not compared
  - E0 is gone
r2 (before any GPU run; rules r2 and r3, teammate's list): the fallback path (fallback, control_fb): the accepted demonstration nearest to the centre, taken by the rule's
  distance from the pinned selections, its npz by sha256; a missing seed must be one the run script recorded as failed twice; the tags and the changed sentence A.
r3 (teammate's review): bind refuses parts of one policy from two checkpoints; a cell with both its parts must have the chain's recount.
r4 (teammate's review): nosafety.

  prepare            conditions.json, args/<cond>.txt (the rows' argument files), meta/joint_state.json (the dataset's, sha256 as the ceilings and the policy runs
                     recorded), ref/<cond>_demo.json (the setup.json of a training demonstration)
  bind               after the chain's end: policies.json (the finished parts of each policy's cells) and ref/<cond>_policy.json; every part's arguments are the same
                     but for FREE_POLICY and those of conditions.json. Prints no outcome
  tokens COND KIND   KIND = demo | policy: one argument per line (without --seeds, --out, --policy-port, --nominal)
  argcheck COND DIR KIND   DIR/setup.json args against the policy run's own (KIND control | blind) or the demonstrations' own (KIND demo): only the
                     named keys may differ; also the runner commit, dirty False, and --nominal as KIND wants
  demo COND DIR      the nominal demonstration is accepted (demo_selection.judge) and fits E_s: prints its npz
  control COND DIR   the three self-replays: PASS when at least 2 of 3 succeed
  fallback COND      the fallback demonstration is the pinned file, accepted, and fits E_s: prints its npz
  control_fb COND DIR DIR DIR   the fallback path's three self-replays: the second episode (seed S) of three processes; the first is only looked for
  served COND DIR LOG   the replay log: every episode fed from this demo, tick counts = E_s * 10
  summary OUT        every blind episode judged as the policy's (elrobot_eval_summary.episode_row), counted a second time from the raw json,
                     paired with the policies by seed (exact McNemar); the policies' own rows must equal the chain's recount
  followcheck COND DIR   each replayed episode against its demonstration: the knife in the hand, and every stroke's depth (exit 3: not a replay of the path)
"""
import glob, hashlib, json, math, os, sys
from pathlib import Path

X = Path(__file__).resolve().parent
OD = "<LOGS>/onearm_dice_policy/"
ROWS = (OD + "allveg_r1/allveg_rows_r2.json", "78aaabce")
AV = Path("<LOGS>/final_veg/policy_design/allveg")
INPUTS = (str(AV / "eval_inputs_r4.json"), "1f7674e0")  # the chain's inputs: the vegetables, their E files and a training demonstration each
EV = AV / "eval"  # the chain's folder: chain.log, cells_final.json, recount/
META = str(AV / "ds_merged_final_r1/orig/dice_base/meta/elrobot_joint_state.json")
VEGS, POLS, COMMIT = ("cucumber", "garlic", "potato_gap2"), ("diffusion", "smolvla"), "436e58b6f1695247def0841436d2ff5bb5a56339"
POSTHOC = {("cucumber", "diffusion"): "[사후] 정책 결과를 본 뒤 추가한 대조"}  # RULE_E1V, first section
MIN_PAIRS = 10
SEL = {"cucumber": ("cucumber_20261219_003542/sel/selection_20261219_003602.json", "98b409c7", 6), "garlic": ("garlic_20261219_073031/sel/selection_20261219_073050.json", "2dfb9f6e", 48),
       "potato_gap2": ("potato_gap2_20261219_143638/sel/selection_20261219_143656.json", "1a18b570", 47)}  # the fallback demonstrations' seeds: RULE_E1V_r2 section 1
FREE_POLICY = {"out", "policy_port", "seeds", "joint_state_meta", "nominal"}  # joint_state_meta: another path, the same sha256 (checked)
FREE_DEMO = {"out", "seeds", "nominal"}


def die(msg):
    print("REFUSED:", msg); sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pinned(pm):
    p, m = pm; b = Path(p).read_bytes()
    return json.loads(b) if hashlib.md5(b).hexdigest().startswith(m) else die(f"{p} is not md5 {m}")


def episodes(run):
    out = {}
    for p in glob.glob(run + "/**/ep_*.json", recursive=True):
        if Path(p).stem[3:].isdigit() and out.setdefault(int(Path(p).stem[3:]), p) != p: die(f"two records of seed {Path(p).stem[3:]} under {run}")
    return out


def server_of(p):
    """The server of a chunk, from <chunk>.server.json, which the run script writes before the runner starts (the runner records no host)."""
    return json.loads(Path(str(Path(p).resolve().parent) + ".server.json").read_text())["server"]


def badjson(d):
    """After a stop from outside: the episode records that do not parse (cut off while written), one per line."""
    for p in sorted(Path(d).glob("ep_*.json")):
        try: json.loads(p.read_text())
        except ValueError: print(p)


def nosafety(d):
    """The episodes with an npz and no safety record, one per line: a tool's fault, not a verdict on the episode."""
    for p in sorted(Path(d).glob("ep_?????.npz")):
        if not (p.parent / f"safety_{p.stem}.json").is_file(): print(p)


def conds():
    return json.loads((X / "conditions.json").read_text())


def demo_tokens(p):
    t = [l.rstrip("\n") for l in open(p) if l.strip()]
    for f in ("--seeds", "--out", "--nominal", "--policy-port", "--episode-s"):
        if f in t: die(f"{f} in the demonstration arguments")
    if any(any(ch.isspace() for ch in a) for a in t): die("whitespace in an argument")
    return t


def nearest(k):
    """The fallback demonstration of RULE_E1V_r2 section 1: the accepted one with the least max(|x| / 10 mm, |y| / 10 mm, |yaw| / 15 deg)."""
    f, m, want = SEL[k]; doc = pinned((OD + "allveg_r1/selections/" + f, m)); c = []
    for r in next(v for v in doc.values() if isinstance(v, list) and v and isinstance(v[0], dict) and "episode_json" in v[0]):
        if r["state"] != "accepted": continue
        w = json.load(open(r["episode_json"]))["draw"]; x, y = (1e3 * v for v in w["shift_m"])
        c.append((max(abs(x) / 10, abs(y) / 10, abs(w["yaw_deg"]) / 15), r["seed"], dict(fallback_seed=r["seed"], distance=0.0, shift_mm=[round(x, 1), round(y, 1)], yaw_deg=round(w["yaw_deg"], 1),
                  start_m=w["start_m"], npz=r["npz"], npz_sha256=r["npz_sha256"], selection=f)))
    c.sort(key=lambda x: x[:2]); c[0][2]["distance"] = round(c[0][0], 2)
    return c[0][2] if c[0][1] == want else die(f"{k}: the nearest accepted demonstration is seed {c[0][1]}, the rule says {want}")


def prepare():
    if (X / "conditions.json").exists(): die("conditions.json exists")
    rows, inp = pinned(ROWS)["rows"], pinned(INPUTS); veg = {v["key"]: v for v in inp["vegetables"]}; doc = {}
    if tuple(veg) != VEGS: die(f"the inputs' vegetables are {tuple(veg)}")
    (X / "meta" / "joint_state.json").write_bytes(Path(META).read_bytes()); msha = sha(X / "meta" / "joint_state.json"); rec = {}
    for k in VEGS:
        r = rows[k]; e = json.load(open(veg[k]["e_json"]))
        if r["commit"] != COMMIT or r["tree"] != inp["worktree"] or hashlib.md5(Path(r["args"]).read_bytes()).hexdigest() != r["args_md5"]: die(f"{k}: the row's commit, tree or argument file")
        if (e["schema"], e["food_key"], e["runner_commit"]) != ("allveg_episode_s/v1", k, COMMIT): die(f"{k}: the E file")
        t = demo_tokens(r["args"])
        if t[t.index("--mode") + 1] != "dice" or t[t.index("--background") + 1] != "kitchen_mesh": die(f"{k}: mode or background")
        (X / "args" / f"{k}.txt").write_text("\n".join(t) + "\n")
        src = veg[k]["setup_json"]; (X / "ref" / f"{k}_demo.json").write_bytes(Path(src).read_bytes()); rec[f"{k}_demo.json"] = dict(source=src, sha256=sha(X / "ref" / f"{k}_demo.json"))
        doc[k] = dict(tree=r["tree"], commit=COMMIT, b=0, bg="kitchen_mesh", path=k, E_s=e["E_s"], first_seed=900, meta=str(X / "meta" / "joint_state.json"), meta_sha256=msha,
                      args_sha256=sha(X / "args" / f"{k}.txt"), e_json=veg[k]["e_json"], demo_args=r["args"], fallback_seed=SEL[k][2], fallback=nearest(k))
    (X / "ref" / "SHA256.json").write_text(json.dumps(rec, indent=1) + "\n")
    (X / "conditions.json").write_text(json.dumps(doc, indent=1) + "\n"); print(json.dumps({k: (v["E_s"], v["first_seed"]) for k, v in doc.items()}), "meta", msha[:8])


def finished_parts():
    """{veg: {policy: {first seed: folder}}} of the chain's finished parts, by the chain's own test (eval_allveg_r6.sh part_done and precision_ok)."""
    import re
    out = {k: {p: {} for p in POLS} for k in VEGS}; last = {}
    for m in re.finditer(r"^\[[^]]*\] (\w+) (\w+) part (\d+) start \(try \d+\) -> (\S+)$", (EV / "chain.log").read_text(), re.M): last[m[1], m[2], int(m[3])] = m[4]
    for (p, k, s), d in sorted(last.items()):
        if k not in out or p not in POLS or s not in (900, 910): die(f"chain.log names {p} {k} part {s}")
        try: q = json.loads((Path(d) / "server_precision.json").read_text()); log = (Path(d) / "eval.log").read_text()
        except (OSError, ValueError): continue
        if q.get("ok") is True and q.get("device") == "cuda" and re.search(r"^end: 10 episodes of kitchen_mesh", log, re.M): out[k][p][s] = d
    return out


def same_args(name, s, r, free):
    """s, r: two setup.json documents; refused when an argument outside free, or the food's or robot's place, differs."""
    a, b = s["args"], r["args"]; diff = {x: (a.get(x), b.get(x)) for x in set(a) | set(b) if a.get(x) != b.get(x) and x not in free}
    if diff: die(f"{name}: args differ: {diff}")
    for x in ("block_size", "robot_pos", "dx"):
        if s.get(x) != r.get(x): die(f"{name} {x}: {s.get(x)} vs {r.get(x)}")


def bind():
    if (X / "policies.json").exists(): die("policies.json exists")
    C, parts = conds(), finished_parts(); rec, ck = {}, {p: {} for p in POLS}
    for k in VEGS:
        ref = None
        for p in POLS:
            for s0, d in parts[k][p].items():
                f = Path(d) / f"chunk_{s0:05d}" / "setup.json"; s = json.load(open(f))
                ck[p][str(f.parent)] = json.load(open(f.parent / "eval_run.json"))["checkpoint_md5"]
                if len(set(ck[p].values())) != 1: die(f"{p}: parts from different checkpoints: {ck[p]}")
                if sorted(episodes(d)) != list(range(s0, s0 + 10)): die(f"{d}: not the ten episodes of {s0}")
                if s["args"]["seeds"] != [s0, 10] or s["args"]["episode_s"] != C[k]["E_s"] or s["args"].get("nominal"): die(f"{f}: seeds, E_s or nominal")
                if s["joint_policy"]["state_meta"]["sha256"] != C[k]["meta_sha256"] or s["runner"].get("commit") != COMMIT or s["runner"].get("dirty") is not False: die(f"{f}: meta or runner")
                if ref is None:
                    ref = s; n = f"{k}_policy.json"; (X / "ref" / n).write_bytes(f.read_bytes()); rec[n] = dict(source=str(f), sha256=sha(X / "ref" / n))
                same_args(str(f), s, ref, FREE_POLICY)
        if ref is None: (X / "stopped" / f"{k}.txt").write_text("no finished policy part: the arguments have no policy run to be checked against, and nothing to pair with\n")
    (X / "ref" / "SHA256_policy.json").write_text(json.dumps(rec, indent=1) + "\n")
    (X / "policies.json").write_text(json.dumps(dict(schema="e1v_policies/v1", chain_log_sha256=sha(EV / "chain.log"), checkpoint_md5={p: next(iter(v.values()), None) for p, v in ck.items()}, parts=parts), indent=1) + "\n")
    print("BOUND", {k: {p: sorted(parts[k][p]) for p in POLS} for k in VEGS})


def tokens(k, kind):
    c = conds()[k]; t = (X / "args" / f"{k}.txt").read_text().split("\n")[:-1]
    if kind == "policy":
        for f in ("--mode", "--dice-board-gap-mm"):
            i = t.index(f); del t[i:i + 2]
        t = ["--mode", "policy", "--dice-eval", "--action-mode", "joint", "--joint-state-meta", c["meta"], "--episode-s", str(c["E_s"])] + t
    print("\n".join(t))


def ref_doc(n):
    rec = json.loads((X / "ref" / ("SHA256_policy.json" if n.endswith("_policy.json") else "SHA256.json")).read_text())[n]
    return json.loads((X / "ref" / n).read_text()) if sha(X / "ref" / n) == rec["sha256"] else die(f"ref/{n} is not the recorded file")


def argcheck(k, d, kind):
    c = conds()[k]; s = json.load(open(Path(d) / "setup.json")); a = s["args"]
    ref, free = (f"{k}_demo.json", FREE_DEMO) if kind == "demo" else (f"{k}_policy.json", FREE_POLICY)
    same_args(f"{k} {kind} vs {ref}", s, ref_doc(ref), free)
    if bool(a.get("nominal")) != (kind in ("demo", "control")): die(f"nominal {a.get('nominal')} for {kind}")
    if kind != "demo" and s["joint_policy"]["state_meta"]["sha256"] != c["meta_sha256"]: die("meta sha256")
    if s["runner"].get("commit") != c["commit"] or s["runner"].get("dirty") is not False: die(f"runner {s['runner']}")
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


def fallback(k):
    import numpy as np
    c = conds()[k]; f = c["fallback"]
    if sha(f["npz"]) != f["npz_sha256"]: die(f"{f['npz']} is not the selection's file")
    n = len(np.load(f["npz"])["joint_cmd"]); j = json.load(open(f["npz"][:-4] + ".json"))
    if j["seed"] != c["fallback_seed"] or j["draw"]["start_m"] != f["start_m"]: die("the fallback demonstration's seed or draw")
    if 0.1 * n > c["E_s"]: die(f"demo {0.1 * n} s is longer than E_s {c['E_s']}")
    print(f["npz"])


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


GRIP_TOL = {"e1": (0.01, 0.01)}  # knife in the hand against the demonstration's [mm, deg]. e1: the ElRobot's knife hangs on a fixed joint
# (160 policy episodes: 0)
DRIFT_TOL = (2.0, 2.0)  # e1: the measured play of the knife joint [mm, deg] (policy episodes: up to 0.41 mm, 0.86 deg)
N_COMPARISONS = 6  # RULE_E1V section 3, also when a stopped food or an unfinished cell leaves fewer
SHALLOW_MM = 3.0  # a stroke whose lowest edge is this much above the demonstration's own stroke (elrobot_eval_summary.SHALLOW_MM)
STUCK_MM = 5.0  # validity: the median episode's worst stroke is more than this above the demonstration's: the knife does not follow the path


def is_fallback(k):
    return (X / "paths" / f"{k}_fallback.txt").is_file()


def path_rec(k):
    """[npz, sha256] of the path in use: the fallback's once it was taken."""
    return (X / "paths" / (f"{k}_fallback.txt" if is_fallback(k) else f"{k}.txt")).read_text().split()


def path_of(k):
    return path_rec(k)[0]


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


def control_fb(k, *dirs):
    """RULE_E1V_r3 section 1.3: seed S as the second episode of three processes. A process without its record: a failure, and its hand and depth are not shown."""
    c = conds()[k]; S = c["fallback_seed"]; out = {}
    if len(dirs) != 3 or not is_fallback(k): die("three folders, after the fallback was taken")
    for i, d in enumerate(dirs, 1):
        p = episodes(d).get(S); out[i] = dict(success=False, record=False) if p is None else dict(success=rows_of(c["tree"], {S: p})[S][0]["success"], **follow(k, p, "e1"))
        if p is not None and out[i]["order"] != 1: die(f"{p}: order {out[i]['order']}, not the second of its process")
    n = sum(x["success"] for x in out.values()); good = n >= 2 and all(x.get("grip_ok") and x.get("depth_ok") for x in out.values())
    print("PASS" if good else "FAIL", f"{k} fallback self-replay {n}/3 (seed {S}, the second of its process each time)", json.dumps(out)); sys.exit(0 if good else 1)


def served(k, d, log):
    c = conds()[k]; doc = json.load(open(log)); n = len(episodes(d)); want = int(round(c["E_s"] * 10)); ep = doc["episodes"]
    src = path_rec(k)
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


SENTENCE = {"A": "이 정책은 정해진 경로 하나를 재생한 것보다 더 자주 성공했다. 카메라를 쓴다는 간접 근거다. 카메라를 가린 정책은 돌리지 않아서 증명은 아니다.",
            "B": "정책과 눈 감은 재생의 차이를 확인하지 못했다. 이 배치 폭에서는 성공률이 카메라 사용의 증거가 아니다.",
            "C": "정해진 경로 하나가 정책보다 더 자주 성공했다. 이 정책의 성공률은 카메라 사용의 증거가 아니다."}  # RULE_E1_r1 section 6
SENTENCE_A_FB = "차이가 카메라를 쓴 덕분인지, 재생 경로가 가운데에서 벗어난 탓인지 가를 수 없다."  # RULE_E1V_r2 section 1.5


def policy_success(k, p, parts):
    """{seed: success} of one policy's cell, judged as the blind episodes are; equal to the chain's independent recount when the cell has one."""
    out = {}
    for s0, d in parts.items():
        rw = rows_of(conds()[k]["tree"], episodes(d)); out.update({s: bool(s in rw and rw[s][0]["success"]) for s in range(int(s0), int(s0) + 10)})
    rc = EV / "recount" / f"{p}_{k}.json"
    if rc.is_file():
        want = {e["seed"]: bool(e["success"]) for e in json.loads(rc.read_text())["backgrounds"]["kitchen_mesh"]["episodes"]}
        if want != out: die(f"{p} {k}: not the chain's recount: {sorted(s for s in set(want) | set(out) if want.get(s) != out.get(s))}")
    elif len(parts) == 2: die(f"{p} {k}: both parts are finished but the chain has no recount")
    return out


def summary(out):
    if Path(out).exists(): die(f"{out} exists")
    C = conds(); bound = json.loads((X / "policies.json").read_text())["parts"]
    if bound != json.loads(json.dumps(finished_parts())): die("the chain has other finished parts than when the replay was bound (policies.json)")
    doc = {"schema": "e1v_blind_replay/v1", "rule": "RULE_E1V_r3_coord_ko.md", "tools_sha256": sha(__file__), "conditions": {}, "comparisons": {}}; B = {}
    for k, c in C.items():
        d = X / "runs" / f"blind_{k}"; stop = X / "stopped" / f"{k}.txt"
        if stop.is_file(): doc["conditions"][k] = {"stopped": stop.read_text().strip()}; continue
        want = range(c["first_seed"], c["first_seed"] + 20); eps = {s: p for s, p in episodes(str(d)).items()} if d.is_dir() else {}
        if set(eps) - set(want): die(f"{k}: seeds outside the range")
        unsafe = [s for s, p in eps.items() if Path(p).with_suffix(".npz").is_file() and not (Path(p).parent / f"safety_{Path(p).name}").is_file()]
        if unsafe: die(f"{k}: no safety record for {unsafe}: run safety_posthoc.py again (CPU), nothing is summed")
        gone = sorted(set(want) - set(eps)); tw = X / "twice_failed.txt"; known = sorted(int(x.split()[1]) for x in (tw.read_text().splitlines() if tw.is_file() else []) if x.split()[0] == k)
        if gone != known: die(f"{k}: seeds without a record {gone}, failed twice {known}")
        rw = rows_of(c["tree"], eps); B[k] = {s: bool(s in rw and rw[s][0]["success"]) for s in want}; kk = sum(B[k].values())
        doc["conditions"][k] = dict(background=c["bg"], seeds=[want[0], want[-1]], commit=c["commit"], run=str(d.resolve()), path_npz=path_rec(k), k=kk, n=20, wilson95=wilson(kk, 20),
            missing=sorted(set(want) - set(rw)), reasons={str(s): r["reason"] for s, (r, _) in rw.items() if r["reason"]},
            episodes=[dict(r, server=server_of(eps[s]), follow=follow(k, eps[s], "e1")) for s, (r, _) in rw.items()])
        nf = X / "nominal_failed" / f"{k}.txt"
        doc["conditions"][k].update(fallback=c["fallback"] if is_fallback(k) else None, nominal_failed=nf.read_text().strip() if nf.is_file() else None)
        e = doc["conditions"][k]["episodes"]; doc["conditions"][k]["servers"] = sorted({x["server"] for x in e}); bad = [x for x in e if not x["success"]]
        doc["conditions"][k]["failures"] = dict(too_high=sum(not x["follow"]["depth_ok"] for x in bad), missed_place=sum(x["follow"]["depth_ok"] for x in bad), no_record=20 - len(e))
    ph = pinned(INPUTS)["posthoc"]
    for k in VEGS:
        f = C[k]["fallback"]
        for p in POLS:
            name, parts = f"{k} {p}", bound[k][p]; tags = [t for t in (POSTHOC.get((k, p)), f"[사후: {ph[k]}]" if k in ph else None, f"[가운데 경로가 아님: 이동 {f['shift_mm']} mm, 회전 {f['yaw_deg']}도, "
                f"손의 출발 위치 {[round(1e3 * v, 1) for v in f['start_m']]} mm]" if is_fallback(k) else None) if t]
            if len(parts) * 10 < MIN_PAIRS or k not in B:
                doc["comparisons"][name] = {"not_compared": f"policy episodes {len(parts) * 10}, blind " + ("run" if k in B else "stopped")}; continue
            pol = policy_success(k, p, parts); blind = {s: B[k][s] for s in pol}; t = mcnemar(pol, blind); kp, kb = sum(pol.values()), sum(blind.values())
            t.update(policy=f"{kp}/{len(pol)}", blind=f"{kb}/{len(blind)}", sentence="A" if t["p"] < 0.05 and kp > kb else "C" if t["p"] < 0.05 else "B")
            t["sentence_text"] = " ".join([SENTENCE_A_FB if t["sentence"] == "A" and is_fallback(k) else SENTENCE[t["sentence"]], *tags])
            t["policy_cell"] = "끝남" if (EV / "recount" / f"{p}_{k}.json").is_file() else "안 끝남, 정책 판정하지 않음"; doc["comparisons"][name] = t
    ps = sorted(((n, t) for n, t in doc["comparisons"].items() if "p" in t), key=lambda x: x[1]["p"]); run = 0.0
    for i, (n, t) in enumerate(ps): run = max(run, min(1.0, (N_COMPARISONS - i) * t["p"])); t["p_holm"] = run
    Path(out).write_text(json.dumps(doc, indent=1, default=str) + "\n")
    for k, c in doc["conditions"].items(): print(k, "failures", c.get("failures"))
    for k, c in doc["conditions"].items(): print(k, c.get("stopped") or f"{c['k']}/{c['n']} {c['wilson95']} missing {c['missing']}")
    for n, t in doc["comparisons"].items(): print(n, t)


if __name__ == "__main__":
    f = sys.argv[1]; {"prepare": prepare, "bind": bind, "badjson": badjson, "nosafety": nosafety, "tokens": tokens, "argcheck": argcheck, "demo": demo, "control": control, "fallback": fallback, "control_fb": control_fb, "served": served, "followcheck": followcheck, "summary": summary}[f](*sys.argv[2:])
