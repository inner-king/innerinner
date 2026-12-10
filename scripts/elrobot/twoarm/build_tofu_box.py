# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the tofu box asset for the two-arm tofu episodes (T1, coder 2, 2026-11-13; the looks, 2026-11-14). CPU only: run it in the
simfoundry-editor env, which has usd-core.

  /path/to/miniforge3/envs/simfoundry-editor/bin/python build_tofu_box.py [--look flat|texture] [OUT_DIR]

The flat look (the default) is written to tofu/assets/tofu_box_flat unless OUT_DIR says otherwise. The texture look copies the existing
tofu block's diffuse map beside its asset. It has no default folder: the texture asset in tofu/assets/tofu_box is not rebuilt by accident,
so its folder must be named to rebuild it.
"""

import argparse, os
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from simfoundry.cutting import box_asset  # noqa: E402

ASSETS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/twoarm/tofu/assets'))
#: The existing tofu block's diffuse map (research 3's scene): the texture look copies it.
TEXTURE_SRC = ((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/scenes/lidar_kitchen_full_lidar_onionfit_tofu22p5mm/s14_og/tofu_block/tofu_block_Kd.png'
))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv=None):
    """Write the asset of the chosen look; returns 0. The file names and their sha256 are printed for the record."""
    parser = argparse.ArgumentParser(description="Build the tofu box asset (flat by default).")
    parser.add_argument("--look", choices=box_asset.LOOKS, default="flat")
    parser.add_argument("out_dir", nargs="?", help="the folder for tofu_box.usda (flat: default tofu/assets/tofu_box_flat)")
    args = parser.parse_args(argv)
    if args.out_dir is not None:
        out = Path(args.out_dir)
    elif args.look == "flat":
        out = ASSETS / "tofu_box_flat"
    else:
        parser.error("the texture look needs OUT_DIR: the texture asset in tofu/assets/tofu_box is not rebuilt by default")
    texture = TEXTURE_SRC if args.look == "texture" else None
    path = box_asset.write_box_usd(out / "tofu_box.usda", texture_src=texture, look=args.look)
    print("wrote", path, "look", args.look, "sha256", _sha256(path))
    if args.look == "texture":
        png = out / box_asset.TOFU_TEXTURE_NAME
        print("texture", png, "sha256", _sha256(png))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
