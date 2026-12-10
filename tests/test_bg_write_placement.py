# SPDX-License-Identifier: Apache-2.0
"""The placement writer, scripts/cutting/bg_placement/write_placement.py (CODER_BRIEF_bg_runner).

It runs on a small synthetic floor with the rule's frozen document and scoring camera: the USD's triangles and its layer list are
stood in for, so no real background is scored. One test lists the real USDs' layers (pxr, the simfoundry-editor environment).
"""

import copy, os
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "scripts" / "cutting"), str(ROOT / "scripts" / "cutting" / "bg_placement")]

import background_placement as BP  # noqa: E402
import backgrounds as BG  # noqa: E402
import control  # noqa: E402
import placement as P  # noqa: E402
import write_placement as W  # noqa: E402

ONEARM = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy'))
RULE = ONEARM / "BG_PLACEMENT_RULE_v1.4_codelead_ko.md"
CAMERA = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/topdown_camera_20261128_214129.json'))
REPLACED = ("mailbox", "droid1_norobot", "throwaway", "droid2", "droid2_0", "droid2_270")
needs_rule = pytest.mark.skipif(not (RULE.is_file() and CAMERA.is_file()), reason="the rule or its camera is not on this machine")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def pose_of(background_id):
    pose = W.config_of(background_id)["pose"]
    if pose is None:
        return np.eye(3), np.zeros(3)
    return Rot.from_quat(pose[3:]).as_matrix(), np.asarray(pose[:3], float)


# ------------------------------------------------------------------------------------------------ the writer
# research 1's base v9b3, the values the loader reads (test_bg_placement.py holds the same copy of the file)
def _base_doc(scene_sha):
    from test_bg_placement import _V9B3_COPY

    doc = copy.deepcopy(_V9B3_COPY)
    doc["counter_support"]["check_world"]["scene_json_sha256"] = scene_sha
    return doc


class Bench:
    """A writer's inputs in a temporary folder: a floor at height h (the posed triangles load_triangles returns), an optional block,
    a stand-in USD and usdz, a scene folder, and a base whose scene hash is that folder's."""

    def __init__(self, tmp, mp, h=0.0, block=None, candidates=True):
        self.tmp = tmp
        self.out = tmp / "onearm_dice_policy" / "bg_placement_TRIAL"
        quad = lambda x0, x1, y0, y1, z: [[(x0, y0, z), (x1, y0, z), (x1, y1, z)], [(x0, y0, z), (x1, y1, z), (x0, y1, z)]]
        tris = quad(-1, 1, -1, 1, h)
        if block is not None:
            tris += quad(*block, h + 0.2)
        self.posed = np.array(tris, dtype=float)
        mp.setattr(P, "load_triangles", lambda usd, pose=None: (self.posed, None, 0))
        self.usd, self.usdz = tmp / "bg.usd", tmp / "bg.usdz"
        self.usd.write_bytes(b"usd stand-in")
        self.usdz.write_bytes(b"usdz stand-in")
        real_config = W.config_of
        mp.setattr(W, "config_of", lambda b: dict(real_config(b), usd=str(self.usd)))
        mp.setattr(W, "usd_layers", lambda usd: [str(self.usdz)])
        self.scene = tmp / "scene"
        (self.scene / "s14_og").mkdir(parents=True)
        (self.scene / W.SCENE_JSON).write_text(json.dumps({"scene": "stand-in"}))
        mp.setattr(P, "BOARDFIT_SCENE_SHA", sha(self.scene / W.SCENE_JSON))
        self.base = tmp / "base.json"
        self.base.write_text(json.dumps(_base_doc(P.BOARDFIT_SCENE_SHA)))
        if candidates:  # three places instead of the whole 5 cm grid of the floor: the writer's logic, not the search
            mp.setattr(P, "candidates", lambda rect, c0: [(0.1, 0.0), (0.0, 0.0), (0.05, 0.0)])
        self.robotbox = tmp / "robotbox.json"
        self.robotbox.write_text(json.dumps({"clusters": []}))

    def argv(self, background, out_name="p_TRIAL.json", *extra):
        a = ["--background", background, "--robot-base-json", str(self.base), "--top-camera", str(CAMERA), "--scene",
             str(self.scene), "--rule", str(RULE), "--trial", "--out", str(self.out / out_name), *extra]
        if background in W.ARM_BOX_BACKGROUNDS:
            a += ["--robotbox", str(self.robotbox)]
        return a

    def write(self, background, out_name="p_TRIAL.json"):
        assert W.main(self.argv(background, out_name)) == 0
        return json.loads((self.out / out_name).read_text())


@needs_rule
@pytest.mark.parametrize("background", REPLACED)
def test_the_written_pose_moves_the_usd_points_as_the_rules_two_forms(tmp_path, monkeypatch, background):
    doc = Bench(tmp_path, monkeypatch, h=-0.0199).write(background)
    R_bg, t_bg = pose_of(background)
    p = np.random.default_rng(1).uniform(-2, 2, (1000, 3))
    mine = Rot.from_quat(doc["ori_xyzw"]).apply(p) + doc["pos"]
    cstar, cg = np.asarray(doc["c_star_xy"]), np.asarray(doc["c_g_xy"])
    R_new, t_new = P.background_pose(doc["psi_deg"], R_bg, t_bg, cstar, cg, doc["dz_m"])
    assert np.abs(mine - (p @ R_new.T + t_new)).max() < 1e-9
    # placement_transform_check.py's form A: c_g3 + Rz(-psi) (T_bg p - c*3) + dz e_z
    A = Rot.from_euler("z", -np.radians(doc["psi_deg"])).apply(p @ R_bg.T + t_bg - np.r_[cstar, 0.0]) + np.r_[cg, 0.0]
    A[:, 2] += doc["dz_m"]
    assert np.abs(mine - A).max() < 1e-9
    assert doc["psi_deg"] == BG.background(background).yaw_deg


@needs_rule
def test_the_c_background_top_comes_to_z_0_once_not_twice(tmp_path, monkeypatch):
    # the inventory's C: the surface at -19.94 mm. The USD's own points are the posed surface taken back through (R_bg, t_bg).
    bench = Bench(tmp_path, monkeypatch, h=-0.01994)
    doc = bench.write("droid1_norobot")
    R_bg, t_bg = pose_of("droid1_norobot")
    raw = (bench.posed.reshape(-1, 3) - t_bg) @ R_bg  # R_bg^T (T - t_bg)
    placed = Rot.from_quat(doc["ori_xyzw"]).apply(raw) + doc["pos"]
    assert np.abs(placed[:, 2]).max() <= 0.001  # the top stands at z 0: 0.020 was not added a second time
    assert doc["dz_m"] == pytest.approx(0.01994, abs=1e-9) and doc["z_offset_m"] == 0.020
    assert doc["h_m"] == pytest.approx(-0.01994, abs=1e-9) and abs(doc["placed_top_m"]) <= 0.001


@needs_rule
def test_a_z_offset_that_disagrees_with_the_measured_height_writes_nothing(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch, h=-0.015)  # 5 mm from C's 0.020
    assert W.main(bench.argv("droid1_norobot")) == W.EXIT_NO_PLACE
    assert not bench.out.exists()


@pytest.mark.parametrize("h, background, dz", [(0.0006, "droid2", 0.0), (-0.0009, "mailbox", 0.0), (0.004, "throwaway", -0.004),
                                              (-0.01994, "droid1_norobot", 0.01994)])
def test_the_height_change(h, background, dz):
    assert W.height_change(h, background) == pytest.approx(dz, abs=1e-12)


@needs_rule
def test_the_same_inputs_write_the_same_bytes_but_for_the_time(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch)
    bench.write("droid2", "a_TRIAL.json")
    bench.write("droid2", "b_TRIAL.json")
    texts = [(bench.out / n).read_text() for n in ("a_TRIAL.json", "b_TRIAL.json")]
    strip = lambda t: "\n".join(line for line in t.splitlines()  # noqa: E731
                                if not any(line.strip().startswith(f'"{k}":') for k in W.VOLATILE_KEYS))
    assert W.VOLATILE_KEYS == ("written",) and strip(texts[0]) == strip(texts[1]) and '"written":' in texts[0]


@needs_rule
@pytest.mark.parametrize("arm, w_top, source", [(None, 0.40, "기본값(키 없음)"), (0.42, 0.47, "arm_top_z_above_counter_m + 0.05"),
                                                (0.30, 0.40, "arm_top_z_above_counter_m + 0.05")])
def test_the_work_top_comes_from_the_base_and_is_measured_and_recorded(tmp_path, monkeypatch, arm, w_top, source):
    bench = Bench(tmp_path, monkeypatch)
    base = json.loads(bench.base.read_text())
    if arm is not None:
        base["arm_top_z_above_counter_m"] = arm
        bench.base.write_text(json.dumps(base))
    seen = []
    real = P.Background.measure.__func__

    def measure(cls, *a, **k):
        seen.append(k.get("w_top"))
        return real(cls, *a, **k)

    monkeypatch.setattr(P.Background, "measure", classmethod(measure))
    doc = bench.write("droid2")
    assert seen == [pytest.approx(w_top, abs=1e-12)], "the surface is measured to this top"
    assert doc["w_top_m"] == pytest.approx(w_top, abs=1e-12) and doc["w_top_source"] == source
    assert doc.get("arm_top_z_above_counter_m") == arm and ("arm_top_z_above_counter_m" in doc) is (arm is not None)


@needs_rule
@pytest.mark.parametrize("value", [-1.0, float("nan"), 1.2, "0.4"])
def test_a_bad_arm_top_writes_nothing(tmp_path, monkeypatch, capsys, value):
    bench = Bench(tmp_path, monkeypatch)
    base = json.loads(bench.base.read_text())
    base["arm_top_z_above_counter_m"] = value
    bench.base.write_text(json.dumps(base))
    assert W.main(bench.argv("droid2")) == W.EXIT_BASE
    assert not bench.out.exists() and "arm_top_z_above_counter_m" in capsys.readouterr().err


@needs_rule
def test_the_file_records_its_inputs_and_choice(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch)
    doc = bench.write("mailbox")
    assert doc["schema"] == "bg_placement/v1" and doc["trial"] is True and doc["background_id"] == "mailbox"
    assert set(BP.REQUIRED) <= set(doc)
    i = doc["inputs"]
    assert (i["usd"]["sha256"], i["usd_layers"][0]["sha256"]) == (sha(bench.usd), sha(bench.usdz))
    assert i["robot_base_json"]["sha256"] == sha(bench.base) and i["top_camera_json"]["sha256"] == sha(CAMERA)
    assert i["scene_json"]["sha256"] == sha(bench.scene / W.SCENE_JSON) and i["robotbox_json"]["sha256"] == sha(bench.robotbox)
    assert i["rule_md5"] == "f302bf5bf1ee442de6ba4c59ed33d893" and i["close_cells"] == 0 and i["zband"] is None
    assert doc["c_star_xy"] == [0.0, 0.0]  # the candidate nearest the usable rectangle's centre
    assert doc["conditions"]["passing"] == 3 and doc["conditions"]["chosen"]["V_bad_cells"] == 0
    assert set(doc["tool"]) >= {"commit", "generator_sha256"} and doc["tool"]["generator_sha256"] == sha(P.__file__)


@pytest.mark.parametrize("background, zband", [("mailbox", None), ("throwaway", None), ("droid1_norobot", 0.15), ("droid2", 0.15),
                                               ("droid2_0", 0.15), ("droid2_270", 0.15)])
def test_each_background_reads_the_inventorys_row(background, zband):
    cfg = W.config_of(background)
    assert cfg["zband"] == zband and cfg["name"].startswith(W.CONFIG_PREFIX[background])


def test_the_d_prime_candidates_pick_one_row_each_and_it_is_the_90_degree_rows_but_for_the_turn():
    """config_of takes exactly one row of control.CONFIGS for each id (the three droid_v2 rows must not be mistaken for each other), and
    the rows hold the same USD, pose and zband and the same close cells: only the turn (and the inventory's class shares) differs."""
    rows = {b: W.config_of(b) for b in ("droid2", "droid2_0", "droid2_270")}
    assert len({id(r) for r in rows.values()}) == 3
    assert {b: r["yaw"] for b, r in rows.items()} == {"droid2": 90, "droid2_0": 0, "droid2_270": 270}
    assert {b: BG.background(b).yaw_deg for b in rows} == {b: r["yaw"] for b, r in rows.items()}, "the turn the row measures at is the one the run uses"
    for b in ("droid2_0", "droid2_270"):
        assert {k: rows[b][k] for k in ("usd", "pose", "zband", "close", "board")} == {k: rows["droid2"][k] for k in ("usd", "pose", "zband", "close", "board")}
    assert [r["name"] for r in rows.values()] == ["droid_v2 90 deg", "droid_v2 0 deg", "droid_v2 270 deg"]


def test_the_d_prime_candidates_take_a_robot_box_file_and_the_other_d_and_c_do_not():
    assert {"droid2_0", "droid2_270"} <= set(W.ARM_BOX_BACKGROUNDS) and not {"droid2", "droid1_norobot"} & set(W.ARM_BOX_BACKGROUNDS)
    assert all(BG.BACKGROUNDS[b].learn is False for b in ("droid2_0", "droid2_270")), "evaluation only"


@needs_rule
def test_no_passing_candidate_writes_nothing(tmp_path, monkeypatch, capsys):
    bench = Bench(tmp_path, monkeypatch, block=(-0.5, 0.5, -0.5, 0.5))  # a slab 0.2 m up, over every candidate's work volume
    assert W.main(bench.argv("droid2")) == W.EXIT_NO_PLACE
    assert not bench.out.exists() and "no candidate of 3" in capsys.readouterr().err


@needs_rule
def test_a_rejected_base_writes_nothing(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch)
    doc = json.loads(bench.base.read_text())
    doc["counter_support"]["on_counter_share"] = 0.99
    bench.base.write_text(json.dumps(doc))
    assert W.main(bench.argv("droid2")) == W.EXIT_BASE
    assert not bench.out.exists()


@needs_rule
def test_the_support_travels_with_each_candidate(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch)
    centres = []
    real = P.base_counter_support
    monkeypatch.setattr(P, "base_counter_support", lambda path, centre, psi, **kw: (centres.append(tuple(centre)),
                                                                                   real(path, centre, psi, **kw))[1])
    bench.write("droid2")
    assert set(centres) >= {(0.1, 0.0), (0.0, 0.0), (0.05, 0.0)}


def test_choose_refuses_one_support_for_every_candidate():
    one = P.Support(pedestal=np.zeros((4, 2)), on_top=np.zeros((3, 2)))
    with pytest.raises(TypeError, match="support_at"):
        P.choose(None, 0.0, one)


@pytest.mark.parametrize("trial, name, ok", [
    (True, "onearm_dice_policy/bg_placement_TRIAL/m_TRIAL.json", True),
    (True, "onearm_dice_policy/bg_placement_TRIAL/m.json", False),
    (True, "onearm_dice_policy/bg_placement/m_TRIAL.json", False),
    (True, "elsewhere/bg_placement_TRIAL/m_TRIAL.json", False),
    (False, "onearm_dice_policy/bg_placement/m.json", True),
    (False, "onearm_dice_policy/bg_placement/m_TRIAL.json", False),
    (False, "onearm_dice_policy/bg_placement_TRIAL/m.json", False),
])
def test_a_trial_file_goes_only_to_the_trial_folder_by_its_name(tmp_path, trial, name, ok):
    if ok:
        W.check_out(tmp_path / name, trial)
    else:
        with pytest.raises(W.Refused):
            W.check_out(tmp_path / name, trial)


def test_an_existing_file_is_not_overwritten(tmp_path):
    out = tmp_path / "onearm_dice_policy" / "bg_placement" / "m.json"
    out.parent.mkdir(parents=True)
    out.write_text("{}")
    with pytest.raises(W.Refused, match="not overwritten"):
        W.check_out(out, False)


def test_research_1s_v9b3_is_a_trial_base():
    v9b3 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/placement/v9b3_robot_base_20261130_220854.json'))
    assert "a06ee70a66a8538535742471e716ceadb497fb5977982cb1f9400a96833fb14d" in W.TRIAL_BASE_SHA256
    if v9b3.is_file():
        assert sha(v9b3) in W.TRIAL_BASE_SHA256


@needs_rule
def test_a_base_in_the_trial_list_makes_a_trial_file_without_the_flag(tmp_path, monkeypatch):
    bench = Bench(tmp_path, monkeypatch)
    monkeypatch.setattr(W, "TRIAL_BASE_SHA256", (sha(bench.base),))
    argv = [a for a in bench.argv("droid2") if a != "--trial"]
    assert W.main(argv) == 0
    assert json.loads((bench.out / "p_TRIAL.json").read_text())["trial"] is True
    plain = argv[:-1] + [str(bench.tmp / "onearm_dice_policy" / "bg_placement" / "p.json")]
    assert W.main(plain) == W.EXIT_INPUT  # a trial base cannot be written as a final file


@needs_rule
@pytest.mark.parametrize("background", ["droid2_0", "droid2_270"])
def test_a_d_prime_candidate_is_refused_without_a_robot_box_and_d_with_one(tmp_path, monkeypatch, background):
    bench = Bench(tmp_path, monkeypatch)
    argv = bench.argv(background)
    i = argv.index("--robotbox")
    assert W.main(argv[:i] + argv[i + 2:]) == W.EXIT_INPUT, "no --robotbox: refused"
    assert not bench.out.exists()
    assert W.main(bench.argv("droid2", "d_TRIAL.json", "--robotbox", str(bench.robotbox))) == W.EXIT_INPUT, "D (90 deg) takes none"
    assert not bench.out.exists()


@needs_rule
@pytest.mark.parametrize("what", ["rule", "camera", "robotbox"])
def test_the_writer_refuses_other_inputs_than_the_rules(tmp_path, monkeypatch, what):
    bench = Bench(tmp_path, monkeypatch)
    argv = bench.argv("mailbox")
    if what == "robotbox":
        i = argv.index("--robotbox")
        del argv[i:i + 2]
    else:
        flag = "--rule" if what == "rule" else "--top-camera"
        i = argv.index(flag) + 1
        other = tmp_path / ("other" + Path(argv[i]).suffix)
        other.write_bytes(Path(argv[i]).read_bytes() + b"\n")
        argv[i] = str(other)
    assert W.main(argv) == W.EXIT_INPUT
    assert not bench.out.exists()


@pytest.mark.parametrize("background, layers", [("mailbox", []), ("throwaway", []), ("droid1_norobot", ["droid_v1.usdz"]),
                                                ("droid2", ["droid_v2.usdz"]), ("droid2_0", ["droid_v2.usdz"]),
                                                ("droid2_270", ["droid_v2.usdz"])])
def test_the_real_usds_layers(background, layers):
    pytest.importorskip("pxr")
    usd = Path(W.config_of(background)["usd"])
    if not usd.is_file():
        pytest.skip("the background is not on this machine")
    assert [Path(x).name for x in W.usd_layers(usd)] == layers
