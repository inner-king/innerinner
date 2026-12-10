"""두부 합성 에피소드 한 판의 장면 모음 그림 (12-08 밤, v1·v2 공용).

들어가는 것: 에피소드 폴더(top/, wrist/, states.jsonl, meta.json)
하는 일   : 단계가 바뀌는 곳(칼질마다 내리기 가운데·들기 끝 등)과 처음·끝에서 프레임을 골라 탑뷰(두부 둘레 잘라냄) | 손목을
            두 칸씩 붙이고, 위에 시각·단계를 적는다. 맨 위 줄에 meta 요약(과제·두께·붙음·DART 등).
나오는 것 : <out> (JPEG)
실행: ${PYTHON:-python3} scripts/cutting/tofu_gs/episode_sheet.py <에피소드 폴더> <out.jpg> [--n 12]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ep")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--crop", type=int, nargs=4, default=(300, 120, 900, 620), help="탑뷰 자를 곳 x0 y0 x1 y1")
    a = ap.parse_args()
    E = Path(a.ep)
    rows = [json.loads(l) for l in open(E / "states.jsonl")]
    meta = json.load(open(E / "meta.json"))
    n = len(rows)
    # 단계 묶음(숫자 포함)마다 가운데·끝 → 너무 많으면 고르게 줄임
    keys = [0]
    for i in range(1, n):
        if rows[i]["phase"] != rows[i - 1]["phase"]:
            keys.append(i - 1)
    keys.append(n - 1)
    want = [k for k in keys if rows[k]["phase"].startswith(("push", "up", "rest", "approach", "saw"))] + [0, n - 1]
    want = sorted(set(want))
    if len(want) > a.n:
        want = [want[int(round(j))] for j in np.linspace(0, len(want) - 1, a.n)]
    while len(want) < a.n:
        want = sorted(set(want + [int(x) for x in np.linspace(0, n - 1, a.n)]))[: a.n]
    x0, y0, x1, y1 = a.crop
    tiles = []
    for i in want:
        t = cv2.imread(str(E / f"top/{rows[i]['i']:04d}.jpg"))[y0:y1, x0:x1]
        w = cv2.imread(str(E / f"wrist/{rows[i]['i']:04d}.jpg"))
        if w is None:
            w = np.zeros((720, 1280, 3), np.uint8)
        tile = np.hstack([cv2.resize(t, (360, 300)), cv2.resize(w, (533, 300))])
        cv2.putText(tile, f"{rows[i]['t']:.1f}s {rows[i]['phase']}", (8, 24), 0, 0.65, (0, 0, 255), 2)
        tiles.append(tile)
    if len(tiles) % 2:
        tiles.append(np.zeros_like(tiles[0]))
    body = np.vstack([np.hstack(tiles[j:j + 2]) for j in range(0, len(tiles), 2)])
    head = np.full((70, body.shape[1], 3), 255, np.uint8)
    l1 = f"seed {meta.get('seed')} {meta.get('kind', 'v1')}: {meta.get('task', '')}"
    l2 = (f"thick(real cm) {meta.get('thick_real_cm', '')}  hold {meta.get('adhesion', {}).get('hold_real_cm', '-')} cm  "
          f"stuck_end {meta.get('stuck_end', '-')}  recut {meta.get('recut', '-')}  dart {meta.get('dart', '-')}  "
          f"sag {meta.get('sag_deg', '-')} roll {meta.get('roll_deg', '-')}  frames {meta.get('frames')}")
    cv2.putText(head, l1, (10, 28), 0, 0.8, (0, 0, 0), 2)
    cv2.putText(head, l2, (10, 58), 0, 0.6, (0, 0, 0), 1)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, np.vstack([head, body]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("저장", a.out, "프레임", [rows[i]["i"] for i in want])


if __name__ == "__main__":
    main()
