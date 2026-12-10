# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""eval_episode_s.py: E from the two training backgrounds' fake final selections (EVAL_READINESS spec 1; 2 backgrounds since 12-03: 0 and 1)."""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "scripts" / "cutting" / "policy"), str(REPO / "scripts" / "cutting")]
import eval_episode_s as EE  # noqa: E402

LENGTHS = {0: [24.0, 24.3], 1: [25.1, 26.4], 2: [24.8, 25.0], 3: [23.0, 24.0]}  # train episode lengths per background [s]
HOLD = {0: 32.0, 1: 22.0, 2: 25.0, 3: 30.0}  # one holdout per background: only background 0's is longer than E (26.4 + 5)


def _episode(folder, seed, length, knife="v5b_visual", gap=-1.0, base="62ba25e0" + "0" * 56):
    folder.mkdir(parents=True, exist_ok=True)
    setup = folder / "setup.json"
    if not setup.exists():
        # the runner's shape: the gap as {"value", "source"} (tofu_policy_episodes.py setup_doc["dice_board_gap_mm"])
        setup.write_text(json.dumps({"knife": {"key": knife}, "dice_board_gap_mm": {"value": gap, "source": "CLI"},
                                     "robot_files": {"robot_base": {"sha256": base}}}))
    n = int(round(length * 10))
    npz = folder / f"ep_{seed:05d}.npz"
    np.savez(npz, t=np.arange(n) * 0.1)
    (folder / f"ep_{seed:05d}.json").write_text("{}")
    return {"seed": seed, "state": "accepted", "episode_json": str(folder / f"ep_{seed:05d}.json"), "npz": str(npz),
            "npz_sha256": hashlib.sha256(npz.read_bytes()).hexdigest()}


def _selections(tmp_path, change=None, backgrounds=(0, 1)):
    change = change or {}
    paths = []
    for b in backgrounds:
        run = tmp_path / f"bg{b}" / "chunk"
        kw = change.get(("run", b), {})
        rows = [{**_episode(run, 1000 * b + i, s, **kw), "role": "train"} for i, s in enumerate(LENGTHS[b])]
        rows.append({**_episode(run, 1000 * b + 9, HOLD[b], **kw), "role": "holdout"})
        longest = max((r for r in rows if r["role"] == "train"), key=lambda r: EE.DS.episode_length_s(r["npz"]))
        doc = {"status": "final", "background_index": b, "eval_rule_r10_md5": EE.DS.R10_MD5, "rows": rows,
               "code": {"commit": "5e44879", "dirty": False},
               "max_episode_s": {"s": EE.DS.episode_length_s(longest["npz"]), "seed": longest["seed"], "npz_sha256": longest["npz_sha256"]}}
        doc.update(change.get(b, {}))
        p = tmp_path / f"selection_b{b}.json"
        p.write_text(json.dumps(doc))
        paths.append(p)
    return paths


def test_e_is_the_longest_train_episode_plus_five_seconds_and_the_long_holdouts_are_listed(tmp_path):
    doc = EE.compute(_selections(tmp_path))
    assert doc["E_s"] == pytest.approx(31.4) and doc["ticks"] == 314 and doc["pad_s"] == 5.0
    assert doc["longest"]["background_index"] == 1 and doc["longest"]["seed"] == 1001 and doc["longest"]["s"] == pytest.approx(26.4)
    assert [(h["background_index"], h["seed"]) for h in doc["holdout_longer_than_E"]] == [(0, 9)]
    assert doc["common"] == {"knife": "v5b_visual", "dice_board_gap_mm": -1.0, "base_sha256": "62ba25e0" + "0" * 56,
                             "eval_rule_r10_md5": EE.DS.R10_MD5, "commit": "5e44879"}
    assert sorted(s["background_index"] for s in doc["selections"]) == [0, 1] and all(len(s["sha256"]) == 64 for s in doc["selections"])


@pytest.mark.parametrize("case, text", [
    ("one", "1 selection"),
    ("four", "4 selection"),
    ("eval_only_background", "not [0, 1]"),
    ("dprime_background", "not [0, 1]"),
    ("dup_background", "not [0, 1]"),
    ("provisional", "status 'provisional'"),
    ("rule", "picking rule"),
    ("commit", "code commit"),
    ("dirty", "dirty"),
    ("knife", "differ in (knife"),
    ("gap", "differ in (knife"),
    ("base", "differ in (knife"),
    ("npz_changed", "not the bytes"),
    ("length", "its length"),
    ("max_understated", "its length"),
    ("gap_number", "not the runner's record"),
])
def test_what_is_not_one_set_is_refused(tmp_path, case, text):
    change = {"dup_background": {1: {"background_index": 0}}, "eval_only_background": {1: {"background_index": 2}},
              "dprime_background": {1: {"background_index": 4}}, "provisional": {1: {"status": "provisional"}},
              "rule": {1: {"eval_rule_r10_md5": "x"}}, "commit": {1: {"code": {"commit": "other", "dirty": False}}},
              "dirty": {0: {"code": {"commit": "5e44879", "dirty": True}}}, "knife": {("run", 1): {"knife": "v5_visual"}},
              "gap": {("run", 1): {"gap": 1.0}}, "base": {("run", 1): {"base": "f" * 64}}}.get(case)
    paths = _selections(tmp_path, change, backgrounds=(0, 1, 2, 3) if case == "four" else (0, 1))
    if case == "one":
        paths = paths[:1]
    if case == "npz_changed":
        np.savez(tmp_path / "bg1" / "chunk" / "ep_01001.npz", t=np.arange(264) * 0.1, extra=np.zeros(1))
    if case == "length":
        doc = json.loads(paths[1].read_text())
        doc["max_episode_s"]["s"] = 30.0
        paths[1].write_text(json.dumps(doc))
    if case == "max_understated":  # research 1's case: background 1's record names its 25.1 s row, the train rows hold 26.4 s
        doc = json.loads(paths[1].read_text())
        r = next(x for x in doc["rows"] if x["seed"] == 1000)
        doc["max_episode_s"] = {"s": EE.DS.episode_length_s(r["npz"]), "seed": 1000, "npz_sha256": r["npz_sha256"]}
        paths[1].write_text(json.dumps(doc))
    if case == "gap_number":  # a setup.json whose gap is a bare number is not the runner's
        setup = tmp_path / "bg1" / "chunk" / "setup.json"
        doc = json.loads(setup.read_text())
        doc["dice_board_gap_mm"] = -1.0
        setup.write_text(json.dumps(doc))
    with pytest.raises(EE.EError, match=None) as err:
        EE.compute(paths)
    assert text in str(err.value), str(err.value)


def test_main_writes_once_and_refuses_an_existing_output(tmp_path, capsys):
    paths = _selections(tmp_path)
    out = tmp_path / "e.json"
    assert EE.main(["--selection", *map(str, paths), "--out", str(out)]) == 0
    first = out.read_bytes()
    assert json.loads(first)["E_s"] == pytest.approx(31.4)
    assert EE.main(["--selection", *map(str, paths), "--out", str(out)]) == 2 and "written once" in capsys.readouterr().err
    assert out.read_bytes() == first


def test_a_real_demonstration_setup_json_is_read():
    """A copy of a real chunk's setup.json (demo_b16c4f9_kitchen_mesh/chunk_00000, old knife): the facts come out, no traceback."""
    doc = json.loads((REPO / "tests" / "data" / "onearm_demo_setup_b16c4f9_chunk0.json").read_text())
    assert EE.run_facts(doc) == ("v4_handmade", -1.0, "62ba25e0128de5c59ec827fbb69441cbfd2ad37546591972d39f02bd3cddf44d")
