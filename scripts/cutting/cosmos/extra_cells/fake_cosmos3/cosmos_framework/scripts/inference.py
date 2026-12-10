"""가짜 Cosmos 3 추론(로컬 흐름 시험용, 10-15): python -m cosmos_framework.scripts.inference -i spec들 -o 폴더 --checkpoint-path ...
진짜처럼 입력(vision_path)을 해상도 등급·비율에 맞춰 '비율 지켜 키운 뒤 가운데 자르기' 하고, 프레임 수를 4k+1 로 늘려
<o>/<name>/vision.mp4 와 sample_outputs.json 을 쓴다. 생성은 하지 않는다(입력을 그대로 옮김).
진짜와 같은 모양의 로그 줄을 찍는다: 'Saved sample args to …/sample_args.json', 'Saved transfer outputs to …/sample_outputs.json'.
실패 흉내(데이터 생성 노트북 시험용): 환경 변수 FAKE_FAIL=이름,…  → --keep-going 처럼 'Error generating sample' 줄만 찍고 다음으로,
FAKE_CRASH=이름 → 그 영상 도중 프로세스가 종료 코드 1 로 끝남. FAKE_SLEEP=초(영상 하나에 걸리는 시간 흉내, 기본 0.3)."""
import json, math, os, sys, time
from pathlib import Path
import cv2
SIZE = {("480", "4,3"): (736, 544), ("720", "4,3"): (1104, 832), ("256", "4,3"): (320, 256)}
a = sys.argv[1:]
if "--help" in a:
    print("usage: inference.py -i INPUT_FILES ... -o OUTPUT_DIR [--checkpoint-path X] [--offload-guardrail-models] [--keep-going]")
    sys.exit(0)
i, o = a.index("-i"), a.index("-o")
specs = sorted(x for x in a[i + 1:o])            # 진짜도 경로 순서로 돈다(common/args.py: sorted(set(paths)))
out = Path(a[o + 1])
ck = a[a.index("--checkpoint-path") + 1] if "--checkpoint-path" in a else "Cosmos3-Nano"
fail = set(filter(None, os.environ.get("FAKE_FAIL", "").split(",")))
crash = set(filter(None, os.environ.get("FAKE_CRASH", "").split(",")))
print(f"Loading checkpoint {ck}", flush=True)
print(f"Loaded {len(specs)} samples", flush=True)
for sp in specs:
    d = json.loads(Path(sp).read_text())
    W, H = SIZE[(d["resolution"], d["aspect_ratio"])]
    (out / d["name"]).mkdir(parents=True, exist_ok=True)
    (out / d["name"] / "sample_args.json").write_text(json.dumps(d))
    print(f"[10-15 00:00:00|job=|INFO|inference.py:1849:_generate_transfer_batch] [RANK 0] Saved sample args to '{out / d['name'] / 'sample_args.json'}'", flush=True)
    time.sleep(float(os.environ.get("FAKE_SLEEP", "0.3")))
    if d["name"] in crash:
        print(f"Sampling:  40%|████      | 14/35 — 가짜 중단({d['name']})", flush=True)
        sys.exit(1)
    if d["name"] in fail:
        print(f"[10-15 00:00:00|job=|ERROR|inference.py:280:_handle_sample_exception] Error generating sample '{d['name']}': 가짜 실패(FAKE_FAIL)", flush=True)
        if "--keep-going" not in a:
            sys.exit(1)
        continue
    cap = cv2.VideoCapture(str(Path(sp).parent / d["vision_path"]))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        h, w = f.shape[:2]
        s = max(W / w, H / h)
        big = cv2.resize(f, (math.ceil(w * s), math.ceil(h * s)), interpolation=cv2.INTER_AREA)
        y0, x0 = int(round((big.shape[0] - H) / 2.0)), int(round((big.shape[1] - W) / 2.0))
        fr.append(big[y0:y0 + H, x0:x0 + W])
    n = math.ceil((len(fr) - 1) / 4) * 4 + 1
    fr += fr[::-1][1:n - len(fr) + 1]
    vw = cv2.VideoWriter(str(out / d["name"] / "vision.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), float(d["fps"]), (W, H))
    for f in fr:
        vw.write(f)
    vw.release()
    (out / d["name"] / "sample_outputs.json").write_text(json.dumps({"status": "success"}))
    print(f"[10-15 00:00:00|job=|SUCCESS|inference.py:1895:_generate_transfer_batch] [RANK 0] Saved transfer outputs to '{out / d['name'] / 'sample_outputs.json'}'", flush=True)
print("flags:", [x for x in a if x.startswith("--")])
