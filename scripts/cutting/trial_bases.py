# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The one-arm ElRobot's trial base files, by sha256: bases for plumbing runs, never the final one (pure: nothing imported).

One list for both of its readers, so they cannot drift apart: bg_placement/write_placement.py marks a placement written from such a
base as a trial, and elrobot_draw.py lets only such a base run without its draw ranges (dice.draw).
"""

TRIAL_BASE_SHA256 = ("a06ee70a66a8538535742471e716ceadb497fb5977982cb1f9400a96833fb14d",)  # research 1's v9b3: not the final base
