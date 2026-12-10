"""Cosmos-Transfer 결과 점검(10-14): 생성 영상이 시뮬의 구조 — 칼자국(오이 조각 사이 경계), 오이 윤곽, 칼, 로봇 — 를 같은 자리에 지켰는지,
깜빡이는지, 오이 색이 어떻게 바뀌었는지 잰다. 우리 과제는 mm 단위(정책 화면 1화소 ≈ 1mm)라, 겉모습이 좋아도 칼자국이 옮겨지면 학습에 못 쓴다.

방법
- 시뮬 경계: export_inputs.py 가 남긴 물체 번호 지도(seg_ids.npz)에서 이웃 화소와 번호가 다른 곳. 종류(겹치면 앞의 것): cut(서로 다른 오이 조각 사이
  = 칼질 면) > knife(칼날·손잡이) > cucumber(오이 ↔ 다른 것) > robot.
- 영상 윤곽: 흑백 → 3×3 흐림 → Canny(50, 150). 경계 화소마다 가장 가까운 윤곽까지 거리, r 화소 안이면 '지켜짐'(재현율).
  r = 3(960 폭에서 3화소 = 정책 화면 320 폭에서 1화소 ≈ 1mm), r = 6 도 같이.
- 기준값: 같은 계산을 시뮬 RGB 에 한 값(우리 그림 자체가 그 경계를 윤곽으로 갖는 비율 = 위쪽 기준)과, 결과를 옆으로 10화소 옮긴 값(어긋났을 때 수준).
- 깜빡임: 안 움직이는 조리대·도마(움직이는 물체에서 15화소 넘게 떨어진 곳)의 프레임 간 밝기 차(0~255 평균 절댓값). 묶음 경계(92→93) 따로.
- 색: 오이 조각 안 평균 RGB(결과 vs 시뮬).

  ~/miniconda3/envs/cutsim/bin/python scripts/cutting/cosmos/check_outputs.py --gen <결과 폴더> [--inputs data/cosmos/ep011] [--out <gen>/check]
      [--pattern "ep004_*.mp4"]   # 입력이 다른 결과가 섞인 폴더(Cosmos 3 는 <이름>/vision.mp4 → <이름>.mp4 사본을 위쪽에 둔다)
결과(--out): compare_<이름>.mp4(시뮬 | 결과 | 결과 + 시뮬 경계: 빨강 칼자국·하늘 칼·노랑 오이 윤곽·분홍 로봇), sheet_<이름>.jpg(칼질 전후),
metrics.json, summary.md
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
KINDS = ["cut", "knife", "cucumber", "robot"]
OVER = {"cut": (255, 40, 40), "knife": (0, 220, 255), "cucumber": (255, 230, 0), "robot": (255, 80, 220)}


def read_video(path):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out


def boundary_masks(ids, piece0):
    """물체 번호 지도 한 장 → 종류별 경계 화소(bool H×W). 이웃(오른쪽·아래)과 번호가 다른 쌍의 양쪽 화소."""
    H, W = ids.shape
    masks = {k: np.zeros((H, W), bool) for k in KINDS}
    for a, b, sl_a, sl_b in ((ids[:, :-1], ids[:, 1:], (slice(None), slice(0, W - 1)), (slice(None), slice(1, W))),
                             (ids[:-1, :], ids[1:, :], (slice(0, H - 1), slice(None)), (slice(1, H), slice(None)))):
        diff = a != b
        pa, pb = a >= piece0, b >= piece0
        kn = np.isin(a, (3, 4)) | np.isin(b, (3, 4))
        rb = np.isin(a, (5, 6)) | np.isin(b, (5, 6))
        cut = diff & pa & pb
        knife = diff & kn & ~cut
        cuc = diff & (pa ^ pb) & ~kn
        rob = diff & rb & ~kn & ~(pa | pb)
        for k, m in zip(KINDS, (cut, knife, cuc, rob)):
            masks[k][sl_a] |= m
            masks[k][sl_b] |= m
    return masks


def fit_to_sim(frame, W, H):
    """생성 영상 한 장을 시뮬 좌표(W×H)로 되돌린다. 비율이 같으면 그냥 크기만 바꾸고, 다르면 Cosmos 3 처럼 '비율 지켜 키운 뒤 가운데
    자르기'(cosmos_framework inference/vision._resize_and_center_crop)를 거꾸로 한다 — 줄인 다음 가운데에 놓고 모자란 가장자리는 늘여 채움.
    (10-15: Cosmos 3 의 4:3 480 판은 736×544 라 960×720 과 비율이 1.5% 달라, 그냥 늘이면 위아래 끝에서 최대 5화소 어긋난다)"""
    fh, fw = frame.shape[:2]
    if abs(fw / fh - W / H) < 0.002:
        return frame if (fh, fw) == (H, W) else cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)
    s = max(fw / W, fh / H)                                  # 시뮬 → 생성 배율(가운데 자르기 전)
    rw, rh = min(W, round(fw / s)), min(H, round(fh / s))
    small = cv2.resize(frame, (rw, rh), interpolation=cv2.INTER_AREA)
    top, left = (H - rh) // 2, (W - rw) // 2
    return cv2.copyMakeBorder(small, top, H - rh - top, left, W - rw - left, cv2.BORDER_REPLICATE)


def edge_dist(rgb):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    e = cv2.Canny(g, 50, 150)
    return cv2.distanceTransform((e == 0).astype(np.uint8), cv2.DIST_L2, 3)


def overlay(rgb, masks):
    o = rgb.copy()
    for k in reversed(KINDS):
        m = cv2.dilate(masks[k].astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
        o[m] = OVER[k]
    return o


def label(img, text):
    im = img.copy()
    cv2.putText(im, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(im, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", required=True, help="생성 영상 폴더(<이름>.mp4). _control_·_mask_ 영상은 건너뜀")
    ap.add_argument("--inputs", default=str(ROOT / "data/cosmos/ep011"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--shift", type=int, default=10, help="어긋났을 때 기준: 결과를 옆으로 이만큼 옮겨 같은 계산")
    ap.add_argument("--no_video", action="store_true")
    ap.add_argument("--pattern", default="*.mp4", help="고를 결과 영상(glob). 입력이 다른 결과가 한 폴더에 섞여 있을 때(10-15 Cosmos 3: ep004·ep011plain)")
    args = ap.parse_args()
    inp, gen = Path(args.inputs), Path(args.gen)
    out = Path(args.out) if args.out else gen / "check"
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((inp / "meta.json").read_text())
    piece0 = min(int(k) for k, v in meta["classes"].items() if v.startswith("cucumber"))
    ids = np.load(inp / "seg_ids.npz")["ids"]
    sim = read_video(inp / "rgb.mp4")
    T, H, W = ids.shape
    chunk = 93
    cuts = [int(round(c["frame"])) for c in meta["cuts"]]
    sheet_frames = sorted({0, *[min(T - 1, c + d) for c in cuts for d in (-6, 8)], T - 1})
    print(f"입력 {inp}: {T}프레임 {W}×{H}, 칼질 프레임 {cuts}")

    # 프레임마다 시뮬 경계·움직이지 않는 곳은 한 번만
    B = [boundary_masks(ids[t], piece0) for t in range(T)]
    moving = [cv2.dilate((ids[t] >= 3).astype(np.uint8), np.ones((31, 31), np.uint8)) > 0 for t in range(T)]
    static = [np.isin(ids[t], (1, 2)) & ~moving[t] for t in range(T)]
    cuc = [ids[t] >= piece0 for t in range(T)]

    def score(frames, shift=0):
        hit = {k: {3: 0, 6: 0} for k in KINDS}
        tot = {k: 0 for k in KINDS}
        for t in range(min(T, len(frames))):
            fr = frames[t] if not shift else np.roll(frames[t], shift, axis=1)
            d = edge_dist(fr)
            for k in KINDS:
                m = B[t][k]
                n = int(m.sum())
                if n:
                    tot[k] += n
                    for r in (3, 6):
                        hit[k][r] += int((d[m] <= r).sum())
        return {k: {f"r{r}": (round(hit[k][r] / tot[k], 3) if tot[k] else None) for r in (3, 6)} | {"px": tot[k]} for k in KINDS}

    def flicker(frames):
        g = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32) for f in frames]
        per = []
        for t in range(min(T, len(g)) - 1):
            m = static[t] & static[t + 1]
            per.append(float(np.abs(g[t + 1][m] - g[t][m]).mean()) if m.any() else 0.0)
        return {"mean": round(float(np.mean(per)), 2), "max": round(float(np.max(per)), 2),
                "chunk_edge": round(per[chunk - 1], 2) if len(per) >= chunk else None}

    def color(frames):
        c = [frames[t][cuc[t]].mean(0) for t in range(min(T, len(frames))) if cuc[t].any()]
        return [round(float(x)) for x in np.mean(c, 0)]

    res = {"inputs": str(inp), "frames": T, "cuts": cuts, "sim_reference": {"edges": score(sim), "flicker": flicker(sim), "cucumber_rgb": color(sim)}}
    vids = [p for p in sorted(gen.glob(args.pattern)) if "_control_" not in p.name and "_mask_" not in p.name]
    if not vids:
        raise SystemExit(f"{gen} 에 결과 mp4 가 없습니다")
    for p in vids:
        frames = read_video(p)
        n = len(frames)
        size = list(frames[0].shape[1::-1]) if frames else None
        if frames and frames[0].shape[:2] != (H, W):
            frames = [fit_to_sim(f, W, H) for f in frames]
        r = {"frames": n, "size": size,
             "edges": score(frames), f"edges_shift{args.shift}": score(frames, args.shift), "flicker": flicker(frames),
             "cucumber_rgb": color(frames)}
        res[p.stem] = r
        print(f"{p.stem}: {n}프레임, 칼자국 r3 {r['edges']['cut']['r3']} (옮기면 {r[f'edges_shift{args.shift}']['cut']['r3']}), "
              f"칼 {r['edges']['knife']['r3']}, 오이 윤곽 {r['edges']['cucumber']['r3']}, 깜빡임 {r['flicker']}", flush=True)
        small = (480, 360)
        rows = []
        for t in sheet_frames:
            if t >= n:
                continue
            row = [label(cv2.resize(sim[t], small), f"sim f{t}"), label(cv2.resize(frames[t], small), p.stem[-18:]),
                   label(cv2.resize(overlay(frames[t], B[t]), small), "gen + sim edges")]
            rows.append(np.concatenate(row, 1))
        if rows:
            cv2.imwrite(str(out / f"sheet_{p.stem}.jpg"), cv2.cvtColor(np.concatenate(rows, 0), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
        if not args.no_video:
            import av
            with av.open(str(out / f"compare_{p.stem}.mp4"), "w") as vo:
                st = vo.add_stream("libx264", rate=meta.get("fps", 25))
                st.width, st.height, st.pix_fmt, st.options = 3 * small[0], small[1], "yuv420p", {"crf": "20"}
                for t in range(min(T, n)):
                    fr = np.concatenate([cv2.resize(sim[t], small), cv2.resize(frames[t], small),
                                         cv2.resize(overlay(frames[t], B[t]), small)], 1)
                    for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                        vo.mux(pk)
                for pk in st.encode():
                    vo.mux(pk)
    (out / "metrics.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    lines = ["| 영상 | 프레임 | 칼자국 r3 (r6) | 칼 r3 | 오이 윤곽 r3 | 로봇 r3 | 칼자국 r3, 10화소 옮김 | 깜빡임 평균/최대/묶음 경계 | 오이 평균 RGB |",
             "|---|---|---|---|---|---|---|---|---|"]

    def row(name, r, shift=None):
        e = r["edges"]
        fl = r["flicker"]
        return (f"| {name} | {r.get('frames', T)} | {e['cut']['r3']} ({e['cut']['r6']}) | {e['knife']['r3']} | {e['cucumber']['r3']} | "
                f"{e['robot']['r3']} | {shift if shift is not None else '-'} | {fl['mean']}/{fl['max']}/{fl['chunk_edge']} | {r['cucumber_rgb']} |")
    lines.append(row("시뮬 입력(기준)", res["sim_reference"]))
    for p in vids:
        r = res[p.stem]
        lines.append(row(p.stem, r, r[f"edges_shift{args.shift}"]["cut"]["r3"]))
    lines += ["", "r3 = 시뮬 경계 화소 중 영상 윤곽이 3화소(정책 화면 약 1mm) 안에 있는 비율. 시뮬 입력 줄이 위쪽 기준, '10화소 옮김'이 어긋났을 때 수준.",
              "깜빡임 = 움직이지 않는 조리대·도마의 프레임 간 밝기 차(0~255). 묶음 경계 = 92→93 프레임(Cosmos 가 93프레임씩 나눠 만든 이음매)."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"→ {out}")


if __name__ == "__main__":
    main()
