# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's safety measurement after a run, on the CPU, outside the GPU loop (EVAL_RULE r4).

For each closed episode of a run folder (its ep_<seed>.json and ep_<seed>.npz both written), the measured joints of every physics
step (step_q) are measured with elrobot_self_eye:

  knife_self   the knife's hulls to the robot outside the hand (per step, exact)
  eye          the wrist camera's eye and near-plane points to the same links and to the box under the base (per step, exact)
  h_ped        every link but the installation links (base_link and the ones only the first joint moves), and the knife, to that
               box: the rule's own measure (exact only under 10 mm; above it a lower bound), over the whole path

and the result goes to safety_ep_<seed>.json (policy/safety_verdict.record_path), written once and never over an existing file. safety_contact is true when any of the
three is 0 mm (to 3 decimals). The base is the one setup.json says the run used, its sha256 checked, and so are the mounts. The
scene is not measured. Readers (policy/safety_verdict.py) count an ElRobot episode without this file as no verdict, never as a
success.

  python safety_posthoc.py <run dir> [--watch [--poll-s 10] [--idle-exit-s 600]]

--watch runs beside a GPU run and measures each episode once it is closed. Give it the CPU cores the run does not use
(taskset), with CUDA_VISIBLE_DEVICES= .
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE / "policy"), str(HERE.parents[1])]  # scripts/cutting, its policy tools, the repository root
import elrobot_knife as EK  # noqa: E402 - the knives: the one a run recorded measures it (its hulls)
import elrobot_onearm as EO  # noqa: E402 - the base file, the pinned mounts and the box under the base (no simulator)
import elrobot_self_eye as SE  # noqa: E402
import safety_verdict as SV  # noqa: E402 - the record's name and schema, as its readers know them

SCHEMA = SV.SCHEMA
DEFINITION = "EVAL_RULE r4: safety_contact when knife_self, eye or h_ped is 0 mm (rounded to 3 decimals)"
RUN_BARS_MM = (10.0, 0.5)  # the intervals recorded: under the rule's bar, and touching [hand]


class SafetyError(ValueError):
    """The run's records do not name a base or mounts this code can check."""


def md5_of(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def sha256_of(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_inputs(run_dir):
    """The base pose, the box, the knife and camera mounts the run used, checked against setup.json's records.

    Raises:
        SafetyError: when setup.json or one of its records is missing, or a file on disk is not the one the run recorded.
    """
    setup_path = Path(run_dir) / "setup.json"
    try:
        setup = json.loads(setup_path.read_text(encoding="utf-8"))
        files = setup["robot_files"]
        base_rec, knife_rec, wrist_rec = files["robot_base"], files["knife_mount"], files["wrist_mount"]
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as err:
        raise SafetyError(f"{setup_path}: no robot_files with the base and the mounts ({err!r})") from err
    try:
        base = EO.load_base(base_rec["path"])
    except EO.BaseError as err:
        raise SafetyError(str(err)) from err
    if base["sha256"] != base_rec["sha256"]:
        raise SafetyError(f"{base_rec['path']}: sha256 {base['sha256']} is not the run's {base_rec['sha256']}")
    key = EK.key_of(setup)  # the knife the run recorded (a run before the knives were keyed is the v4 knife): its hulls measure the run
    try:
        knife = EO.load_knife_mount_pinned(key)
        pins = EK.record(key)
    except (EK.KnifeError, ValueError, OSError) as err:
        raise SafetyError(f"{setup_path}: the knife {key!r} of the run: {err}") from err
    if knife["file_sha256"] != knife_rec["file_sha256"] or knife["T_sha256"] != knife_rec["T_sha256"]:
        raise SafetyError(f"the knife mount {knife_rec} of the run is not this code's")
    recorded = setup.get("knife")
    if isinstance(recorded, dict) and any(recorded.get(k) != pins[k] for k in ("usd_sha256", "mount_sha256", "hulls_sha256", "hand_points_sha256", "textures_sha256")
                                          if k in recorded or k != "textures_sha256"):
        raise SafetyError(f"the knife {key!r} the run recorded ({recorded}) is not the knife this code pins ({pins}): its hulls are not the run's")
    wrist_p = wrist_rec.get("path")
    cam, cam_sha, _ = EO.right_wrist_mount(path=wrist_p if wrist_p and str(wrist_p) != str(EO.WRIST_MOUNT_PATH) else None)
    if cam_sha != wrist_rec["sha256"]:
        raise SafetyError(f"the wrist mount sha256 {wrist_rec['sha256']} of the run is not this code's {cam_sha}")
    box = EO.pedestal_box_entry(base["pos_m"], base["yaw_rad"])
    ped = None if box is None else (box[3]["lo"], box[3]["hi"])
    return {"B": EO.base_pose(base["pos_m"], base["yaw_rad"]), "ped": ped, "T_G_knife": knife["T"],
            "knife": key, "T_G_cam": cam, "focal_mm": wrist_rec.get("focal_mm"),
            "base": {"path": base_rec["path"], "sha256": base["sha256"]}}


def intervals(values, names, bar):
    """The runs of consecutive steps with a value under ``bar`` and one name: [{steps [first, last], name, min_mm}]."""
    out, i = [], 0
    while i < len(values):
        if values[i] is None or not values[i] < bar:
            i += 1
            continue
        j = i
        while j + 1 < len(values) and values[j + 1] is not None and values[j + 1] < bar and names[j + 1] == names[i]:
            j += 1
        out.append({"steps": [i, j], "name": names[i], "min_mm": min(values[i:j + 1])})
        i = j + 1
    return out


def measure(q, inputs):
    """The safety record's measures on a path of measured joints (N, 7).

    Raises:
        SafetyError: for an empty path: there is nothing to call safe.
    """
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 7 or len(q) == 0 or not np.all(np.isfinite(q)):
        raise SafetyError(f"step_q must be a finite (N, 7) path with N > 0, got shape {q.shape}")
    B, T_k, T_c, ped = inputs["B"], inputs["T_G_knife"], inputs["T_G_cam"], inputs["ped"]
    per = []
    for i in range(len(q)):  # one pose a call: each step's own values, exact
        m = SE.self_eye(q[i:i + 1], B, T_k, T_c, ped, knife=inputs.get("knife"), focal_mm=inputs.get("focal_mm"))
        per.append((m["knife_self"], m["eye"]))
    out, contact = {}, {}
    for key, k, name_keys in (("knife_self", 0, ("link", "knife_part")), ("eye", 1, ("mesh",))):
        values = [p[k]["mm"] for p in per]
        step = min(range(len(values)), key=lambda i: values[i])
        out[key] = {"mm": values[step], "step": step, **{n: per[step][k][n] for n in name_keys}}
        names = [per[i][k][name_keys[0]] for i in range(len(per))]
        out[key]["under_mm"] = {f"{bar:g}": intervals(values, names, bar) for bar in RUN_BARS_MM}
    hp = SE.h_ped(q, B, T_k, ped, knife=inputs.get("knife"))
    out["h_ped"] = {"mm": hp["mm"], "step": hp["pose"], "part": hp["part"], "excluded_links": list(SE.installation_links(inputs.get("knife")))}
    contact = {key: out[key]["mm"] == 0.0 for key in ("knife_self", "eye", "h_ped")}
    out.update(contact=contact, safety_contact=any(contact.values()))
    return out


def record(npz_path, inputs, seed):
    """One episode's safety record."""
    t0 = time.perf_counter()
    with np.load(npz_path) as z:
        if "step_q" not in z.files:
            raise SafetyError(f"{npz_path}: no step_q (the ElRobot's measured joints of each step)")
        q = np.asarray(z["step_q"], dtype=float)
    m = measure(q, inputs)
    return {"schema": SCHEMA, "seed": seed, "npz": Path(npz_path).name, "npz_sha256": sha256_of(npz_path), "steps_measured": len(q),
            **m, "knife": inputs.get("knife"), "definition": DEFINITION, "scene": SE.SCENE_NOT_MEASURED, "base": inputs["base"],
            "md5": {"elrobot_self_eye.py": md5_of(SE.__file__), "safety_posthoc.py": md5_of(__file__)},
            "seconds": round(time.perf_counter() - t0, 1)}


def write_once(path, doc):
    """Writes the record to ``path`` through a temporary file and a link, which fails when path is already there."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")
    try:
        os.link(tmp, path)
    finally:
        tmp.unlink()


def closed_episodes(run_dir):
    """(ep json, seed) of every ElRobot episode whose JSON reads and whose arrays are there. The runner writes the arrays first."""
    for j in sorted(Path(run_dir).glob("ep_*.json")):
        if not j.with_suffix(".npz").is_file():
            continue
        try:
            info = json.loads(j.read_text(encoding="utf-8"))
        except json.JSONDecodeError:  # being written: the next pass reads it
            continue
        if info.get("robot") == "elrobot":
            yield j, info["seed"]


def measure_new(run_dir, done, log=print):
    """Measures every closed episode without a record yet; returns how many records were written. ``done`` keeps the episodes
    already dealt with (a record there, or refused), so a watch says each thing once."""
    wrote, inputs = 0, None
    for j, seed in closed_episodes(run_dir):
        target = SV.record_path(j)
        npz = j.with_suffix(".npz")
        if j in done:
            continue
        if target.exists():
            old = json.loads(target.read_text(encoding="utf-8"))
            if old.get("npz_sha256") != sha256_of(npz):
                log(f"[safety] {target.name}: of another npz than {npz.name}; left as it is, so this episode has no verdict")
            done.add(j)
            continue
        try:
            inputs = inputs or run_inputs(run_dir)
            doc = record(npz, inputs, seed)
        except SafetyError as err:
            log(f"[safety] {j.name}: not measured: {err}")
            done.add(j)
            continue
        write_once(target, doc)
        done.add(j)
        wrote += 1
        log(f"[safety] {target.name}: safety_contact {doc['safety_contact']} knife_self {doc['knife_self']['mm']} eye "
            f"{doc['eye']['mm']} h_ped {doc['h_ped']['mm']} mm, {doc['steps_measured']} steps in {doc['seconds']} s")
    return wrote


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--watch", action="store_true", help="keep measuring the episodes as they close")
    ap.add_argument("--poll-s", type=float, default=10.0)
    ap.add_argument("--idle-exit-s", type=float, default=None, help="--watch: stop after this long without a new episode")
    a = ap.parse_args(argv)
    if not a.run_dir.is_dir():
        ap.error(f"{a.run_dir} is not a folder")
    done = set()
    total = measure_new(a.run_dir, done)
    last = time.monotonic()
    while a.watch:
        if a.idle_exit_s is not None and time.monotonic() - last >= a.idle_exit_s:
            break
        time.sleep(a.poll_s)
        n = measure_new(a.run_dir, done)
        if n:
            total, last = total + n, time.monotonic()
    print(f"[safety] {total} record(s) written", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
