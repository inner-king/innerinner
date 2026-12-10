# SPDX-License-Identifier: Apache-2.0
"""Runs the 5c mesh tint on the real scene's mesh_background_0.usd, under the editor env (the one with pxr). Prints one JSON object.

The USD is opened read-only and never saved: its md5 is printed before and after, and the test asserts they are equal. The tint writes
the tinted PNG into the given folder; the texture the reader shows is changed in memory only. Usage:
    simfoundry-editor/bin/python mesh_tint_usd_check.py <mesh_background_0.usd> <out_dir> <tint_r> <tint_g> <tint_b>
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "cutting"))


def main():
    usd, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    tint = [float(v) for v in sys.argv[3:6]]
    import numpy as np
    from PIL import Image
    from pxr import Usd

    import background_apply as BA

    before = hashlib.md5(usd.read_bytes()).hexdigest()
    stage = Usd.Stage.Open(str(usd))  # read-only use: the stage is never saved
    surfaces = BA.mesh_surfaces(stage, "/mesh_background")
    record = BA.apply_mesh_tint(stage, "/mesh_background", tint, out_dir, tag="usd", layer_dir=usd.parent)
    entry = record[0]
    original = np.asarray(Image.open(entry["source"]).convert("RGB")).astype(np.float64)
    tinted = np.asarray(Image.open(entry["tinted_png"]).convert("RGB")).astype(np.float64)
    expected = np.clip(np.round(original * np.asarray(tint)), 0, 255)
    after = hashlib.md5(usd.read_bytes()).hexdigest()
    print(json.dumps({"surfaces": surfaces, "record": record, "tint_pixels_equal": bool(np.array_equal(tinted, expected)),
                      "size": list(original.shape), "usd_md5_before": before, "usd_md5_after": after,
                      "shown_file": str(stage.GetPrimAtPath(surfaces[0]["texture"]).GetAttribute("inputs:file").Get().path)}))


if __name__ == "__main__":
    main()
