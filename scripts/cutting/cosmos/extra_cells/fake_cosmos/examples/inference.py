"""가짜 Cosmos inference.py(로컬 흐름 시험용): -i spec들 -o 폴더. spec 의 video_path 를 <name>.mp4 로 복사하고 진행 줄을 찍는다."""
import json, shutil, sys, time
from pathlib import Path
a = sys.argv[1:]
if "--help" in a:
    print("usage: inference.py [-h] -i INPUT_FILES ... -o OUTPUT_DIR [--disable-guardrails] [--offload-guardrail-models] ...")
    sys.exit(0)
i, o = a.index("-i"), a.index("-o")
specs, out = a[i + 1:o], Path(a[o + 1])
print("Loading the multicontrol model. Multicontrol inference is not strictly equal to single control", flush=True)
for k, s in enumerate(specs):
    d = json.loads(Path(s).read_text())
    print(f"[10-15 00:00:00|INFO|cosmos_transfer2/inference.py:167:generate] [{k + 1}/{len(specs)}] Processing sample {d['name']}", flush=True)
    for c in (1, 2):
        print(f"Generating chunk {c}/2", flush=True)
        time.sleep(0.5)
    vp = (Path(s).parent / d["video_path"])
    shutil.copy(vp, out / f"{d['name']}.mp4")
    (out / f"{d['name']}.txt").write_text(d["prompt"])
    print(f"Generated video saved to {out / d['name']}.mp4", flush=True)
print("flags:", [x for x in a if x.startswith("--")])
