# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The D' candidates' robot box (DPRIME_SELECTION_RULE r1, section 2-1): which clusters of droid_v2's robotbox.py output are the robot's.

robotbox.py (the inventory's tool, md5 6d32b78a...) finds the clusters of mesh above the desk and marks each ``keep`` by a rule of its own:
``near_edge`` (the throwaway's) or ``contains --anchor`` (the control's, with a recorded robot base). droid_v2 has no recorded robot base, and
``near_edge`` keeps only pieces of the far wall. The inventory counted droid_v2's robot-box rays against a box fixed by hand,
HAND_BOX below (v2_droid_final.txt:185 and :280: 250 rays at 90 deg and 576 at 180 deg). This script applies that box to robotbox.py's
output, and writes a new json in the same form (write_placement.py reads its ``clusters``, ``keep``, ``x``, ``y`` and ``height``):

    keep a cluster when its x and y ranges lie wholly inside the hand box's x and y, its z_max is at least the hand box's z0 (0.05 m), and
    it has at least MIN_VERTICES (20) vertices (robotbox.py's own threshold for a cluster worth printing).

The boxes made of the kept clusters are write_placement's usual (placement.arm_boxes_from_clusters: grown by 1 cm, from 1 cm under the desk),
so the rays over a kept cluster's footprint on the desk count too: stricter than the hand box. robotbox.py is not changed. The new json
records the rule, the hand box and its source, the raw json's md5, and each kept cluster's id and vertex count. Nothing is overwritten.

Usage: python droid2_robotbox.py <robotbox.py's json> <new json>
"""
import hashlib
import json
import sys
from pathlib import Path

#: [hand] the inventory's droid_v2 robot box (x0, x1, y0, y1, z0, z1) in the posed scan's frame [m], as bg_inventory_20261128/v2_droid_final.txt
#: prints it: a value somebody chose by hand, not derived from anything (its x and y range and its z0 are this rule's thresholds)
HAND_BOX = (-0.35, 0.15, -0.3, 0.3, 0.05, 1.2)
HAND_BOX_SOURCE = ("onearm_dice_policy/bg_inventory_20261128/v2_droid_final.txt:185 (90 deg: 250 rays) and :280 (180 deg: 576 rays); "
                   "the same box as box_residual.txt's, with z0 0.05")
MIN_VERTICES = 20  # [hand] robotbox.py's own threshold for a cluster worth printing, taken as the rule's
HAND_VALUES = "the hand box's x/y range and z0, and the vertex minimum, are [hand] values (DPRIME_SELECTION_RULE r1 r1)"
RULE = ("keep a cluster whose x and y ranges lie wholly inside the hand box's x and y, whose z_max >= the hand box's z0, and which has "
        ">= 20 vertices (DPRIME_SELECTION_RULE r1, section 2-1)")


def holds(cluster, box=HAND_BOX, min_vertices=MIN_VERTICES):
    """Whether the rule keeps the cluster (a robotbox.py cluster: x, y ranges, z_max, n_vertices)."""
    x0, x1, y0, y1, z0, _ = box
    return bool(cluster["x"][0] >= x0 and cluster["x"][1] <= x1 and cluster["y"][0] >= y0 and cluster["y"][1] <= y1
                and cluster["z_max"] >= z0 and cluster["n_vertices"] >= min_vertices)


def apply_rule(raw, raw_md5, box=HAND_BOX, min_vertices=MIN_VERTICES):
    """The new json's content: robotbox.py's, with each cluster's keep and why set by the rule and the rule's record added."""
    out = dict(raw)
    clusters = []
    for c in raw["clusters"]:
        c = dict(c)
        c["keep"] = holds(c, box, min_vertices)
        c["why"] = "inside the inventory's robot box" if c["keep"] else "not inside the inventory's robot box (or under the vertex minimum)"
        clusters.append(c)
    out["clusters"] = clusters
    out["boxes"] = []  # robotbox.py's own boxes were made by its rule: not these
    out["boxes_above"] = []
    out["keep_rule"] = {"rule": RULE, "hand_box": list(box), "hand_box_source": HAND_BOX_SOURCE, "min_vertices": min_vertices,
                        "hand_values": HAND_VALUES, "raw_json_md5": raw_md5, "raw_label": raw.get("label"), "raw_args": raw.get("args"),
                        "kept": [{"id": c["id"], "n_vertices": c["n_vertices"], "x": c["x"], "y": c["y"], "z_max": c["z_max"]}
                                 for c in clusters if c["keep"]]}
    return out


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        raise SystemExit(__doc__)
    src, dst = Path(argv[0]), Path(argv[1])
    data = src.read_bytes()
    out = apply_rule(json.loads(data), hashlib.md5(data).hexdigest())
    with open(dst, "x", encoding="utf-8") as fh:  # never over an existing file
        fh.write(json.dumps(out, indent=1) + "\n")
    kept = out["keep_rule"]["kept"]
    print(f"{dst}: kept {len(kept)} of {len(out['clusters'])} clusters: {[(k['id'], k['n_vertices']) for k in kept]}")


if __name__ == "__main__":
    main()
