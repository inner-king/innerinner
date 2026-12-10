# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The D' candidates' robot box (scripts/cutting/bg_placement/droid2_robotbox.py): the rule that keeps robotbox.py's clusters inside the
inventory's hand box, on made-up clusters, and, where the probe's output is on this machine, the four clusters the rule names."""

import hashlib, os
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts" / "cutting"), str(ROOT / "scripts" / "cutting" / "bg_placement")]

import droid2_robotbox as D  # noqa: E402
import placement as P  # noqa: E402


def cluster(i, x=(-0.1, 0.0), y=(-0.1, 0.0), z_max=0.1, n=30):
    return {"id": i, "n_vertices": n, "x": list(x), "y": list(y), "z_max": z_max, "height": z_max - 0.0006, "keep": False}


def test_a_cluster_inside_the_box_tall_enough_and_big_enough_is_kept():
    assert D.holds(cluster(1))


@pytest.mark.parametrize("change", [dict(x=(-0.36, 0.0)), dict(x=(-0.1, 0.16)), dict(y=(-0.31, 0.0)), dict(y=(-0.1, 0.31)),
                                    dict(z_max=0.049), dict(n=19)])
def test_each_condition_alone_drops_a_cluster(change):
    assert not D.holds(cluster(1, **change))


@pytest.mark.parametrize("change", [dict(x=(-0.35, 0.15)), dict(y=(-0.3, 0.3)), dict(z_max=0.05), dict(n=20)])
def test_the_limits_are_inclusive(change):
    assert D.holds(cluster(1, **change))


def test_a_cluster_that_only_overlaps_the_box_is_not_kept():
    wall = cluster(295, x=(-1.2, 1.9), y=(-0.14, 2.27), z_max=1.9, n=11768)
    assert not D.holds(wall)


def _raw():
    return {"label": "droid_v2_probe", "args": {"hand_box": list(D.HAND_BOX)}, "h": 0.0006, "boxes": [[1, 2, 3, 4, 5, 6]], "boxes_above": [[1]],
            "clusters": [cluster(551, n=58), cluster(295, x=(-1.2, 1.9), n=11768), cluster(9, n=3), cluster(566, z_max=0.152, n=20)]}


def test_the_new_json_keeps_the_form_and_records_the_rule(tmp_path):
    raw = _raw()
    data = json.dumps(raw).encode()
    out = D.apply_rule(raw, hashlib.md5(data).hexdigest())
    assert [c["id"] for c in out["clusters"]] == [551, 295, 9, 566] and [c["keep"] for c in out["clusters"]] == [True, False, False, True]
    assert all(c["why"] for c in out["clusters"])
    rec = out["keep_rule"]
    assert "[hand]" in rec["hand_values"] and "hand box" in rec["hand_values"] and "vertex minimum" in rec["hand_values"], "the thresholds are named hand values"
    assert rec["hand_box"] == [-0.35, 0.15, -0.3, 0.3, 0.05, 1.2] and "v2_droid_final.txt:185" in rec["hand_box_source"]
    assert rec["raw_json_md5"] == hashlib.md5(data).hexdigest() and [k["id"] for k in rec["kept"]] == [551, 566]
    assert [k["n_vertices"] for k in rec["kept"]] == [58, 20] and rec["min_vertices"] == 20
    assert out["boxes"] == [] and out["boxes_above"] == [], "robotbox.py's own boxes were made by another rule"
    assert raw["clusters"][0]["keep"] is False, "the input is not changed"


def test_write_placement_reads_the_new_json_as_its_arm_boxes():
    out = D.apply_rule(_raw(), "x")
    boxes = P.arm_boxes_from_clusters([c for c in out["clusters"] if c["keep"]])
    assert len(boxes) == 2 and boxes[0][:4] == (-0.11, 0.01, -0.11, 0.01), "the usual 1 cm growth"


def test_the_script_writes_a_new_file_and_never_over_one(tmp_path, capsys):
    src = tmp_path / "raw.json"
    src.write_text(json.dumps(_raw()))
    dst = tmp_path / "new.json"
    D.main([str(src), str(dst)])
    assert json.loads(dst.read_text())["keep_rule"]["raw_json_md5"] == hashlib.md5(src.read_bytes()).hexdigest()
    assert "kept 2 of 4 clusters" in capsys.readouterr().out
    with pytest.raises(FileExistsError):
        D.main([str(src), str(dst)])


PROBE = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/coder1_tools_1202/dprime/robotbox_droid_v2_probe.json'))


@pytest.mark.skipif(not PROBE.is_file(), reason="the probe's output is not on this machine")
def test_on_robotbox_pys_own_droid_v2_output_the_rule_keeps_the_four_clusters_the_rule_text_names():
    raw = json.loads(PROBE.read_text())
    out = D.apply_rule(raw, hashlib.md5(PROBE.read_bytes()).hexdigest())
    assert {(k["id"], k["n_vertices"]) for k in out["keep_rule"]["kept"]} == {(551, 58), (560, 36), (567, 24), (566, 20)}
