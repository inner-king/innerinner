# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ElRobot one-arm runner's knives, each as one bundle of its five pinned files and values (pure: no simulator).

A knife is pinned in five places, and a run must read all five from the same knife:
  usd          the robot + knife USD the scene loads (path and sha256)
  mount        the knife's mount in the gripper, T_G_knife (a json: path and sha256; knife_mount.py makes its rotation orthonormal)
  mpm          the solver's knife: its KnifeGeometry and the knife frame in the knife's link, ``knife_in_link``
  hulls        the collision hulls of the arm's links and of the knife's parts (collider_hulls.npz: path and sha256)
  hand_points  the dice's hand points in the knife frame (elrobot_hand_points.npz: path and sha256)
``KNIFES`` holds one entry for each. The runner takes ``--knife <key>`` (required: a run never takes the knife by omission), writes the
entry's pins to setup.json (``record``), and every reader of the run reads the knife from the key the run recorded: the self and eye check and safety_posthoc take the hulls of that key, never another knife's.

The v4 knife's entry points at the constants the two-arm scripts read (t2_asset_guard.ROBOT_PINS, t2_knife_path, t2_knife_geometry,
elrobot_hand); they are not copied, so the two cannot disagree (tests/test_elrobot_knife.py compares them). Nothing of the two-arm path is
changed by this module.

``v5_visual`` is v4_handmade's physics with a new look (KNIFE_REPLACEMENT_PLAN r1): its mount, solver knife, hulls and hand points are the
SAME OBJECTS as v4_handmade's (references, not copies), and only its USD and its texture files are its own, each pinned by its sha256 (a
pin of None is refused by check_file: a knife whose file is not made yet is not run). knife_visual_check.py is the test of a new USD.

A bundle of episodes is read with one knife (the second door, draw_gate.py): an old record without a knife key is the v4 knife.
"""
import hashlib, os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TWOARM = HERE.parents[1] / "scripts" / "elrobot" / "twoarm"
for _p in (HERE, TWOARM):
    if str(_p) not in sys.path:  # the two-arm modules import one another by their bare names
        sys.path.insert(0, str(_p))

from elrobot_knife_keys import DEFAULT_KEY, KEYS, key_of  # noqa: E402,F401  (the names, readable without this module's imports)
import elrobot_hand as EH  # noqa: E402  (pure numpy)
import t2_asset_guard  # noqa: E402
import t2_knife_geometry  # noqa: E402
import t2_knife_path  # noqa: E402

HULLS_V4_SHA256 = "bf4dcec8c439a6b58a14006a6b4cc2140a05473b28ec1697043c6ab523b6153e"  # scripts/elrobot/twoarm/collider_hulls.npz as pinned 12-03


class KnifeError(ValueError):
    """An unknown knife key, a file that is not the one the knife pins, or a bundle of episodes of more than one knife."""


KNIFES = {
    DEFAULT_KEY: {
        "usd": {"path": t2_asset_guard.ROBOT_PINS["knife_usd"][0], "sha256": t2_asset_guard.ROBOT_PINS["knife_usd"][1]},
        "mount": {"path": t2_knife_path.KNIFE_FRAME, "sha256": t2_knife_path.KNIFE_FRAME_SHA256},
        "mpm": {"geometry": t2_knife_geometry.T2_KNIFE, "knife_in_link": t2_knife_geometry.KNIFE_IN_LINK},
        "hulls": {"path": str(TWOARM / "collider_hulls.npz"), "sha256": HULLS_V4_SHA256},
        "hand_points": {"path": str(EH.POINTS_FILE), "sha256": EH.POINTS_SHA256},
        "textures": {},  # name -> {path, sha256}: the image files the USD reads, each pinned (the v4 knife has none)
    },
}
#: research 3's v5 knife (2026-12-03): the steel-handle USD and the textures it names, in knife_v5/asset (the textures are read relative to the USD)
V5_DIR = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/knife_v5/asset')
V5_TEXTURES = {  # SHA256SUMS_knife_v5.txt (md5 2eab1e227809a213443d8783b4639fb6), the six files knife_wrist_v5_visual.usda names
    "blade_albedo.png": "f607b177ae6d8a5a6b9094f96b45e719131ecd705801f7aa5f1492e972c55947",
    "blade_normal.png": "f25b2c729edbf75cfd44ad7f29aaef5144801db90213082b08fc322e4cba1dd2",
    "blade_roughness.png": "a92e36cb8537d4c7cff241487dc2f5400fd5d6b23f18dde485e89e58e6684ebd",
    "handle_steel_albedo.png": "ed05972ec8bdce9bf9432408c5268189582222f327f94032571dccac14ae1d76",
    "handle_steel_metallic.png": "51fe78ae69da9236b0b38688c6ef7e32609b2ff70d7659913b1394525e76e46b",
    "handle_steel_roughness.png": "85410e09d039d02ece2be7079827cdef9723a5974979b960757e65a7d965e9cc",
}
KNIFES["v5_visual"] = {
    "usd": {"path": f"{V5_DIR}/knife_wrist_v5_visual.usda", "sha256": "7de9b501ab56b0950d5700d46c0f1cc8730de2c7e6f36b788df7c01a73dba4d3"},
    "textures": {name: {"path": f"{V5_DIR}/textures/{name}", "sha256": sha} for name, sha in V5_TEXTURES.items()},
    **{k: KNIFES[DEFAULT_KEY][k] for k in ("mount", "mpm", "hulls", "hand_points")},  # the same objects: the physics is v4's
}


#: research 3's v5b (2026-12-03, the coordinator's choice for the demonstrations): v5's geometry and steel handle, other blade texture values
#: (a lower blade roughness, under RTX's /rtx/reflections/maxRoughness 0.3, so the blade gets traced reflections), in knife_v5/asset_v5b
V5B_DIR = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/knife_v5/asset_v5b')
V5B_TEXTURES = {  # SHA256SUMS_knife_v5b.txt (md5 c32cb03626fa08fca1f4aa3d1b3cea2c), the six files knife_wrist_v5b_visual.usda names
    "blade_albedo.png": "c9f3d54162bee980d0b52b22c81dfe72b7f30ff57ae4185d1032ecd42ca9d2fc",
    "blade_normal.png": "f25b2c729edbf75cfd44ad7f29aaef5144801db90213082b08fc322e4cba1dd2",
    "blade_roughness.png": "2f4eacac4a2cd9c6ffa47036bf5a7a215e70df3389bae778f83c899db516364f",
    "handle_steel_albedo.png": "ed05972ec8bdce9bf9432408c5268189582222f327f94032571dccac14ae1d76",
    "handle_steel_metallic.png": "51fe78ae69da9236b0b38688c6ef7e32609b2ff70d7659913b1394525e76e46b",
    "handle_steel_roughness.png": "85410e09d039d02ece2be7079827cdef9723a5974979b960757e65a7d965e9cc",
}
KNIFES["v5b_visual"] = {
    "usd": {"path": f"{V5B_DIR}/knife_wrist_v5b_visual.usda", "sha256": "74f19c696f2c722faed507c6fe4b0355b0fa51d2969edafeb35e3e29e61042d5"},
    "textures": {name: {"path": f"{V5B_DIR}/textures/{name}", "sha256": sha} for name, sha in V5B_TEXTURES.items()},
    **{k: KNIFES[DEFAULT_KEY][k] for k in ("mount", "mpm", "hulls", "hand_points")},  # the same objects: the physics is v4's
}

#: real-aligned 24.5 x 7.0 cm knife (REAL_ALIGN_PLAN_r3 G1/G9, built by scripts/cutting/tools/build_knife_v6_real245.py)
import numpy as _np  # noqa: E402
from simfoundry.cutting.knife import KnifeGeometry as _KnifeGeometry  # noqa: E402

V6_DIR = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/knife_v6_real245')
V6_KNIFE_GEOM = _KnifeGeometry(
    half_length=0.1225,
    height=0.070,
    belly_length=0.045,     # [hand] straight edge_span covers 12.8 cm tofu + 5.0 cm saw push
    tip_rise=0.012,         # [hand]
    spine_taper=0.090,      # [hand]
    edge_thickness=0.40e-3,
    spine_thickness=1.87e-3,  # [hand] T2_KNIFE default
    bevel_height=0.070,
)
V6_KNIFE_IN_LINK = _np.array([
    [1.0, 0.0, 0.0, 0.1225],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
])
KNIFES["v6_real245"] = {
    "usd": {"path": f"{V6_DIR}/knife_wrist_v6_real245.usda", "sha256": "3f48d4e9bd63d23474223dcff194b3440fb2351a5d92b8eaf9e418a6109fd3c4"},
    "mount": {"path": f"{V6_DIR}/knife_mount_v6_real245.json", "sha256": "79ede9c29ba600761c599e727090dc70b38e192c0c68719ce1f567409d65a3f7"},
    "mpm": {"geometry": V6_KNIFE_GEOM, "knife_in_link": V6_KNIFE_IN_LINK},
    "hulls": {"path": f"{V6_DIR}/collider_hulls_v6_real245.npz", "sha256": "3103838855ce1ba15c95aaa919eb451912fed39582c3350fb72d9ec524407a5b"},
    "hand_points": {"path": f"{V6_DIR}/elrobot_hand_points_v6_real245.npz", "sha256": "076390b47c08995a7ce85c34793399f09fe3b768d2f30b4d0db5b0d632f1a296"},
    "textures": {},
}

#: real-fitted 24.5 x 7.0 cm knife (REAL_KNIFE_MOUNT_FIT_r1.json full_fit.T_G_knife verbatim, DECISIONS 7840, built by build_knife_v7_realfit.py)
V7_DIR = (os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/knife_v7_realfit')
KNIFES["v7_realfit"] = {
    "usd": KNIFES["v6_real245"]["usd"],
    "mount": {"path": f"{V7_DIR}/knife_mount_v7_realfit.json", "sha256": "b9079da9859b87d4a43591dbc7c3de89ac448fd5d034924f40c03a7434c910a5"},
    "mpm": {"geometry": V6_KNIFE_GEOM, "knife_in_link": V6_KNIFE_IN_LINK},
    "hulls": KNIFES["v6_real245"]["hulls"],
    "hand_points": {"path": f"{V7_DIR}/elrobot_hand_points_v7_realfit.npz", "sha256": "7b8b9b5d5f0e697dd773d56ec037b4886e28c78fb382b8611d50e4a62fe491f9"},
    "textures": {},
}


assert tuple(KNIFES) == KEYS, "elrobot_knife_keys.KEYS must list the keys of KNIFES"


def get(key=None):
    """The entry of ``key`` (the default knife for None).

    Raises:
        KnifeError: for a key that is not in KNIFES.
    """
    key = DEFAULT_KEY if key is None else key
    if key not in KNIFES:
        raise KnifeError(f"unknown knife {key!r} (choices: {', '.join(KNIFES)})")
    return KNIFES[key]


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_file(pin, what="file"):
    """The file of a pin ({path, sha256}) is the pinned one.

    Raises:
        KnifeError: when the pin has no sha256 yet (the file is not pinned: the knife is not ready to run), the file cannot be read or it
            hashes to another sha256.
    """
    if pin["sha256"] is None:
        raise KnifeError(f"{what} {pin['path']} has no sha256 pinned yet: the knife is not ready to run")
    try:
        got = sha256_file(pin["path"])
    except OSError as err:
        raise KnifeError(f"{what} {pin['path']} cannot be read ({err})") from err
    if got != pin["sha256"]:
        raise KnifeError(f"{what} {pin['path']}: sha256 {got} is not the pinned {pin['sha256']}")
    return got


def check_textures(entry):
    """Every texture file of an entry is the pinned one (nothing to check for a knife without textures)."""
    return {name: check_file(pin, f"texture {name}") for name, pin in entry["textures"].items()}


def mpm_record(entry):
    """The solver's knife of an entry as plain numbers (every field of the KnifeGeometry and the knife frame in the link)."""
    import dataclasses

    return {"geometry": dataclasses.asdict(entry["mpm"]["geometry"]), "knife_in_link": [list(map(float, r)) for r in entry["mpm"]["knife_in_link"]]}


def record(key=None):
    """The knife of setup.json (added only): the key, each file's sha256 as pinned and the solver's knife."""
    key = DEFAULT_KEY if key is None else key
    entry = get(key)
    return {"key": key, "usd_sha256": entry["usd"]["sha256"], "mount_sha256": entry["mount"]["sha256"], "hulls_sha256": entry["hulls"]["sha256"],
            "hand_points_sha256": entry["hand_points"]["sha256"], "textures_sha256": {n: p["sha256"] for n, p in entry["textures"].items()},
            "mpm": mpm_record(entry)}
