# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The names of the ElRobot one-arm runner's knives, and how a record names its knife (pure python, no import of anything else).

The knives themselves (their five pinned files and values) are elrobot_knife.KNIFES. Their keys are written here as well, because the
tools that only read records (the second door of the demonstration picking and the summaries, draw_gate.py, and the dataset converter, which
runs in the LeRobot environment) must know which keys exist without importing the files of the simulator's side. elrobot_knife.py checks at
import that the two lists are the same, and tests/test_elrobot_knife.py does too.
"""

DEFAULT_KEY = "v4_handmade"
KEYS = (DEFAULT_KEY, "v5_visual", "v5b_visual", "v6_real245", "v7_realfit")  # v5/v5b: visual on v4 physics; v6_real245/v7_realfit: 24.5x7 cm real-aligned bundles


def key_of(doc):
    """The knife key an episode's json or a run's setup.json names: its ``knife`` (a record with a key, or the key itself); a record made
    before the knives were keyed has none and is the v4 knife."""
    knife = doc.get("knife") if isinstance(doc, dict) else None
    if knife is None:
        return DEFAULT_KEY
    return knife["key"] if isinstance(knife, dict) else knife
