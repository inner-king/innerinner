# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The ONE resize of the Diffusion Policy candidate (teammate, 12-10; POLICY_ALT_DP_SMOLVLA_r1 8b4113aa + the teammate's 23:3x rider): LeRobot 0.6.1's
DiffusionConfig.validate_features refuses image features of different shapes, and the top camera is 224 x 304 (H x W) while the wrist is 224 x 224. The top
frame is squeezed (not cropped: a crop could lose the board's edge) to 224 x 224 with PIL BILINEAR, the filter of the runner's wrist resize. Used by BOTH the
DP dataset copy (dp224_convert_r1.py) and the DP policy server wrapper (dp_policy_server_r1.py), so training and serving see the same pixels before encoding.
Nothing else imports it: the ACT and SmolVLA paths are untouched."""
import numpy as np
from PIL import Image

TOP_HW = (224, 224)


def resize_top(img):
    """(H, W, 3) uint8 top frame -> (224, 224, 3) uint8, PIL BILINEAR (aspect squeezed, nothing cut)."""
    a = np.asarray(img)
    if a.dtype != np.uint8 or a.ndim != 3 or a.shape[2] != 3:
        raise ValueError(f"resize_top takes an (H, W, 3) uint8 frame, got {a.dtype} {a.shape}")
    return np.asarray(Image.fromarray(a).resize((TOP_HW[1], TOP_HW[0]), Image.BILINEAR), dtype=np.uint8)


def resize_top_stack(frames):
    """(N, H, W, 3) uint8 -> (N, 224, 224, 3) uint8, frame by frame with resize_top."""
    return np.stack([resize_top(f) for f in np.asarray(frames)], axis=0)
