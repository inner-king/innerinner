# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Which backgrounds the one-arm dicing policy trains on (user decision 2026-12-03 22:0x: B and C leave the training backgrounds, 312 -> 156).

The indices are demo_selection.BACKGROUNDS': 0 A mesh and 1 A P1 are the training backgrounds; the others (2 B mailbox, 3 C, and a later
evaluation-only place) are never in a training sum, an E, or a C6 line. One constant, read by eval_episode_s.py and elrobot_eval_summary.py,
so the two cannot disagree about it.
"""

TRAINING_BACKGROUNDS = (0, 1)
