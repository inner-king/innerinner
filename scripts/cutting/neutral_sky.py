# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""The neutral sky (--skybox neutral, 2026-12-03): a grey in the place of OmniGibson's blue sky.jpg on the dome light.

Why: the dome's texture is a saturated blue (sky.jpg: mean linear RGB 0.34, 0.45, 0.82), so a lighting draw of 2730 K reaches the board as
5440 K and the 3700 K width of the draw is 1360 K on the screen (research 3's REPORT_bg_diversity, 12-03). The dome's colour and intensity
are the run's draw (backgrounds.py: colour of Y = LUMA_TARGET, intensity SKYBOX_INTENSITY_BASE x multiplier) and multiply the texture, so a
grey texture lets the drawn colour temperature through unchanged.

How bright: the grey's linear luminance is that of what the board sees of sky.jpg: the irradiance on an upward face, the luminance of each
row of the picture weighted by cos(theta) sin(theta) over the upper hemisphere (theta from the zenith, row 0 at the top) = 0.43198
[hand, measured 2026-12-03 from /data/datasets/behavior-1k/omnigibson-robot-assets/models/background/sky.jpg]. sRGB-encoded it is 0.68864,
175.6 of 255; the 8-bit value 176 is written (linear 0.4342, 0.5 % off). So at the same draw the board gets the same luminance from the
neutral sky as from the blue one, and none of its blue.

The picture is made here, never downloaded: a small PNG of one grey, written the same bytes every time.
"""

import hashlib
from pathlib import Path

LUMINANCE_LIN = 0.43198  # [hand] the irradiance-equivalent luminance of sky.jpg (module text)
GREY_8BIT = 176  # LUMINANCE_LIN sRGB-encoded (175.6), rounded
SIZE = (32, 16)  # a lat-long picture of one grey: its size does not matter, its shape (2 : 1) is a dome's
MODES = ("og", "neutral")


def grey_linear():
    """The linear value the written grey stands for (GREY_8BIT decoded)."""
    v = GREY_8BIT / 255.0
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def write_neutral_sky(path):
    """Write the grey picture to ``path`` (PNG, 8-bit RGB, SIZE) and return its record: {file, sha256, grey_8bit, linear, source_luminance}."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", SIZE, (GREY_8BIT,) * 3).save(path, format="PNG", optimize=False, compress_level=9)
    return record(path)


def record(path):
    return {"file": str(path), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "grey_8bit": GREY_8BIT,
            "linear": round(grey_linear(), 5), "source_luminance_linear": LUMINANCE_LIN,
            "rule": "irradiance-equivalent luminance of sky.jpg (cos-weighted upper hemisphere), sRGB-encoded"}


def asset_path(value):
    """The path a dome's ``texture_file_path`` reads back as: OmniGibson returns str(Sdf.AssetPath), which is '@<path>@'."""
    text = str(value)
    return text[1:-1] if len(text) >= 2 and text[0] == "@" and text[-1] == "@" else text
