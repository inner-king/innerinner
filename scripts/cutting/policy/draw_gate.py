# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The second door of the ElRobot's draw ranges: what the demo selection and the evaluation summaries read together.

Used by select_demos.py, eval_summary.py, dice_select.py and dice_eval/dice_eval_summary.py on all the episodes one run of the
tool was given. Each ElRobot episode (ep json "robot": "elrobot") must carry the generator's draw_range record (elrobot_draw.py):
without one it is refused, one whose ranges did not come from the base file is read only with --trial, and two different records
are never read together. Other robots' episodes have no such record, are read as before, and take no part in the comparison.

The ElRobot's dice episodes (mode "dice") carry the dice stroke's board gap too (dice_board_gap_mm, from --dice-board-gap-mm): the tools
read them only with ``--board-gap-mm X``, which has no default (a forgotten argument must not read whatever gap the files have), and
every one of them must hold exactly X. An ElRobot policy episode (mode "policy") has no board gap to compare and is not asked for one;
other robots' episodes are not asked either, and a bundle without an ElRobot dice episode needs no --board-gap-mm.

Every ElRobot episode (any mode) names the knife it was run with (ep json ``knife``, a key of elrobot_knife.KNIFES; a record made before the
knives were keyed has none and is the v4 knife). The tools read them only with ``--knife KEY``, which has no default, and every one of them
must be of KEY: episodes of two knives are never read together.

Every ElRobot episode from 2026-12-03 on records whether the floor plane was drawn (ep json ``floor_plane_visible``: {"value", "source",
"collision"}, from --floor-plane-visible): one bundle holds one value, a record without it counting as a value of its own ("unrecorded"),
so the cameras of every episode read together saw the same scene. The sky (ep json ``skybox``: {"mode": "og" | "neutral", "source",
"neutral": the grey's record}, from --skybox) is held to one value the same way, a neutral sky by its picture's sha256.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import elrobot_draw as DR  # noqa: E402
import elrobot_knife_keys as EK  # noqa: E402  (the names only: the tools that read records do not load the knives' files)


class DrawGateError(ValueError):
    pass


def check_bundle(episodes, trial=False, board_gap_mm=None, knife=None):
    """``episodes``: (the ep json's path, its content) of every episode read together. ``board_gap_mm``: --board-gap-mm, or None.
    ``knife``: --knife, a key of elrobot_knife.KNIFES, or None.

    Raises:
        DrawGateError: see the module's text.
    """
    first = None
    for path, info in episodes:
        if info.get("robot") != "elrobot":
            continue
        record = info.get("draw_range")
        if record is None:
            raise DrawGateError(f"{path}: 범위 기록 없음 (an ElRobot episode without draw_range)")
        if not (isinstance(record, dict) and set(record) == {"range", "source"} and record["source"] in DR.SOURCES):
            raise DrawGateError(f"{path}: draw_range is not the generator's record: {record!r}")
        try:
            DR.check_range(record["range"], "draw_range.range")
        except DR.DrawError as err:
            raise DrawGateError(f"{path}: {err}") from None
        if record["source"] != DR.SOURCE_BASE and not trial:
            raise DrawGateError(f"{path}: draw_range.source is {record['source']!r}, not {DR.SOURCE_BASE!r}: a trial's episodes are "
                                f"read only with --trial")
        if first is None:
            first = (path, record)
        elif record != first[1]:
            raise DrawGateError(f"episodes with different draw_range are not read together: {first[0]} has {first[1]}, "
                                f"{path} has {record}")
    elrobots = [(path, info) for path, info in episodes if info.get("robot") == "elrobot"]
    if elrobots:  # the knife: named by the caller, never defaulted, and the same one for the whole bundle
        if knife is None:
            raise DrawGateError(f"{len(elrobots)} ElRobot episode(s) are read only with --knife KEY (no default; one of {', '.join(EK.KEYS)}): "
                                f"{elrobots[0][0]} is of {EK.key_of(elrobots[0][1])!r}")
        if knife not in EK.KEYS:
            raise DrawGateError(f"--knife {knife!r} is not a knife (choices: {', '.join(EK.KEYS)})")
        for path, info in elrobots:  # an old record has no key and is the v4 knife
            key = EK.key_of(info)
            if key != knife:
                raise DrawGateError(f"{path}: the episode's knife is {key!r}, not --knife {knife!r}: episodes of two knives are never read together")
    if elrobots:  # the sky the cameras saw: one value for the bundle (mode, and for neutral the grey's sha256; a record before has none)
        seen = {}
        for path, info in elrobots:
            rec = info.get("skybox")
            value = "unrecorded" if not isinstance(rec, dict) else f"{rec.get('mode')}:{(rec.get('neutral') or {}).get('sha256', '')[:12]}"
            seen.setdefault(value, path)
        if len(seen) > 1:
            raise DrawGateError("episodes whose sky was different are not read together: " + "; ".join(f"{v} ({p})" for v, p in seen.items()))
    if elrobots:  # the floor plane the cameras saw: one value for the bundle (a record from before 2026-12-03 has none, which is its own value)
        seen = {}
        for path, info in elrobots:
            rec = info.get("floor_plane_visible")
            value = rec.get("value") if isinstance(rec, dict) else "unrecorded"
            seen.setdefault(value, path)
        if len(seen) > 1:
            raise DrawGateError("episodes whose floor plane was drawn differently are not read together: "
                                + "; ".join(f"{v} ({p})" for v, p in seen.items()))
    dice = [(path, info) for path, info in episodes if info.get("robot") == "elrobot" and info.get("mode") == "dice"]
    if not dice:
        return
    if board_gap_mm is None:
        raise DrawGateError(f"{len(dice)} ElRobot dice episode(s) are read only with --board-gap-mm X (no default): the dice stroke's board gap "
                            f"of every one of them must be X; {dice[0][0]} has {dice[0][1].get('dice_board_gap_mm', 'none recorded')}")
    for path, info in dice:
        gap = info.get("dice_board_gap_mm")
        if not isinstance(gap, (int, float)) or isinstance(gap, bool):
            raise DrawGateError(f"{path}: no dice_board_gap_mm (an ElRobot dice episode of this code records it): {gap!r}")
        if gap != board_gap_mm:
            raise DrawGateError(f"{path}: dice_board_gap_mm is {gap}, not --board-gap-mm {board_gap_mm}")


def require(ep_jsons, trial=False, board_gap_mm=None, knife=None):
    """check_bundle on the files, before a tool writes or prints anything: SystemExit when it refuses."""
    try:
        check_bundle([(p, json.loads(Path(p).read_text(encoding="utf-8"))) for p in ep_jsons], trial, board_gap_mm, knife)
    except DrawGateError as err:
        raise SystemExit(f"refused: {err}") from None


def take_option(argv, name):
    """(the arguments without ``name VALUE``, VALUE as a float or None), for the tools that read sys.argv themselves."""
    if name not in argv:
        return list(argv), None
    i = argv.index(name)
    try:
        value = float(argv[i + 1])
    except (IndexError, ValueError):
        raise SystemExit(f"refused: {name} takes a number") from None
    return argv[:i] + argv[i + 2:], value


def take_str_option(argv, name):
    """(the arguments without ``name VALUE``, VALUE or None), for the tools that read sys.argv themselves."""
    if name not in argv:
        return list(argv), None
    i = argv.index(name)
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        raise SystemExit(f"refused: {name} takes a value")
    return argv[:i] + argv[i + 2:], argv[i + 1]


def take_trial_flag(argv):
    """(the arguments without --trial, whether it was among them), for the tools that read sys.argv themselves."""
    return [a for a in argv if a != "--trial"], "--trial" in argv
