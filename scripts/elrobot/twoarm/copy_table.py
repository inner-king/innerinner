# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The header table of the T1 copy (episode_tofu.py) rebuilt from its blocks and episode_1b.py (coder 2, 2026-11-14; the code lead's
request after C6: the table can be made again).

For every 두부 전용 block, the table lists as rows the lines of episode_1b.py that the copy removes at the block's place (exact text),
or "(none)" when the block removes nothing. tests/test_elrobot_tofu_copy.py checks the drift rule with the table: the copy without its
header and blocks is episode_1b.py without the listed lines. This module builds those rows from the copy's blocks, and refuses (ValueError)
when no table can satisfy the rule (a blank line that would be listed, or a copy line outside the blocks that episode_1b.py does not have).

Usage:
    python scripts/elrobot/twoarm/copy_table.py            rewrites the table in episode_tofu.py
    python scripts/elrobot/twoarm/copy_table.py --check    exits 1 when the table in the file is not the one this builds
"""

import difflib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
COPY = HERE / "episode_tofu.py"
ONE_B = HERE / "episode_1b.py"
HEADER_START = "# --- T1 copy header"
HEADER_END = "# --- end of the T1 copy header ---"
ROW_PREFIX = "#   두부 전용 "
BLOCK_BEGIN = "# --- 두부 전용 begin: "
BLOCK_END = "# --- 두부 전용 end: "
NONE = "(none)"
IDENTITY_LINES = ('    meta["runner"] = Path(__file__).name  # the copy\'s own identity (T1 copy header, row 2)',
                  '    meta["runner_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()')
NEAR_BLOCK = 8  # a removed line with no block at its place and no holder takes the block just before it, if that is this close


def _outside_and_blocks(lines, hs, he):
    """The copy's lines outside the header, the identity lines and the blocks; the blocks as (name, position among those lines) and their
    bodies (the block's own lines, markers excluded)."""
    outside, blocks, bodies, current = [], [], {}, None
    for idx, line in enumerate(lines):
        if hs <= idx <= he:
            continue
        s = line.strip()
        if current is not None:
            if s.startswith(BLOCK_END):
                current = None
            else:
                bodies[current].append(line)
            continue
        if s.startswith(BLOCK_BEGIN):
            name = s[len(BLOCK_BEGIN):].rstrip(" -")
            if name in bodies:
                raise ValueError(f"the block name {name!r} is used twice")
            blocks.append((name, len(outside)))
            bodies[name] = []
            current = name
            continue
        if line in IDENTITY_LINES:
            continue
        outside.append(line)
    if current is not None:
        raise ValueError(f"the block {current!r} is not closed")
    return outside, blocks, bodies


def table_rows(copy_lines, one_b_lines):
    """The table's rows (without the header's prose), built from the copy's blocks; raises ValueError when the drift rule cannot hold."""
    hs = next(i for i, line in enumerate(copy_lines) if line.startswith(HEADER_START))
    he = next(i for i, line in enumerate(copy_lines) if line.startswith(HEADER_END))
    outside, blocks, bodies = _outside_and_blocks(copy_lines, hs, he)
    names = [name for name, _ in blocks]
    deletions = {name: [] for name in names}
    matcher = difflib.SequenceMatcher(None, one_b_lines, outside, autojunk=False)
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if j2 > j1:
            raise ValueError(f"a copy line outside the blocks is not in episode_1b.py: {outside[j1]!r}")
        at_place = [name for name, pos in blocks if pos == j1]
        for text in one_b_lines[i1:i2]:
            if not text.strip():
                raise ValueError("a blank line of episode_1b.py would be listed as removed: keep the blank lines outside the blocks")
            if at_place:  # the usual case: the block that replaces the line stands at its place
                owner = at_place[0]
            else:
                holders = [name for name in names if text in bodies[name]]  # a line the copy moved into a block
                if holders:
                    owner = holders[0]
                else:  # a removed line next to a block: the block just before it (re-emitted blank lines can shift the place)
                    before = [name for name, pos in blocks if pos <= j1 and j1 - pos <= NEAR_BLOCK]
                    if not before:
                        raise ValueError(f"episode_1b.py line {text!r} is gone, and no block holds it or stands near its place")
                    owner = before[-1]
            deletions[owner].append(text)
    listed = {text for texts in deletions.values() for text in texts}
    rebuilt = [line for line in one_b_lines if line not in listed]
    if rebuilt != outside:
        k = next((i for i, (a, b) in enumerate(zip(rebuilt, outside)) if a != b), min(len(rebuilt), len(outside)))
        raise ValueError(f"the drift rule fails at copy line {k}: episode_1b.py {rebuilt[k:k + 1]!r} against the copy {outside[k:k + 1]!r}")
    rows = []
    for name in names:
        if not deletions[name]:
            rows.append(f"{ROW_PREFIX}{name} | {NONE}")
        rows.extend(f"{ROW_PREFIX}{name} | {text}" for text in deletions[name])
    return rows


def rebuild(copy_text, one_b_text):
    """The copy's text with its table rows replaced by the rows table_rows builds. The prose of the header and every other line stay as they are."""
    lines = copy_text.splitlines()
    hs = next(i for i, line in enumerate(lines) if line.startswith(HEADER_START))
    he = next(i for i, line in enumerate(lines) if line.startswith(HEADER_END))
    rows = table_rows(lines, one_b_text.splitlines())
    header, placed = [], False
    for line in lines[hs:he]:
        if line.startswith(ROW_PREFIX):
            if not placed:
                header.extend(rows)
                placed = True
            continue
        header.append(line)
    if not placed:
        header.extend(rows)
    out = lines[:hs] + header + lines[he:]
    return "\n".join(out) + ("\n" if copy_text.endswith("\n") else "")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    text = COPY.read_text(encoding="utf-8")
    try:
        new = rebuild(text, ONE_B.read_text(encoding="utf-8"))
    except ValueError as err:
        print(f"copy_table: {err}", file=sys.stderr)
        return 1
    if "--check" in argv:
        if new != text:
            print("copy_table: the table in episode_tofu.py is not the one this builds; run it without --check", file=sys.stderr)
            return 1
        print("copy_table: the table is the one this builds")
        return 0
    if new != text:
        COPY.write_text(new, encoding="utf-8")
    print(f"copy_table: {len([line for line in new.splitlines() if line.startswith(ROW_PREFIX)])} rows in {COPY.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
