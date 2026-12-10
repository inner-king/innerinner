"""이슈 #2 T2 판정(S3 실루엣·S4 조각): 생성 영상 안 음식 모양이 D 알파(정답)와 같은 자리·모양인지 잰다.

방법(12-11 lab):
- 정답 = D 알파 > 127(손실 압축이라 127 기준, 이슈 안내).  생성 영상 크기로 늘린 뒤 다시 127 로 나눔.
- 생성 영상의 음식 영역 = SAM 2.1(ultralytics sam2.1_b) 에 '정답 상자(10% 넓힘)'를 주고 얻은 마스크.
  상자 안에서 무엇이 음식인지는 SAM 이 화면만 보고 정한다 → 음식이 상자 안에서 다른 모양·자리로 그려지면 IoU 가 떨어진다.
  한계: 상자를 정답에서 주므로, 음식이 화면에서 아예 사라지거나 상자 밖으로 옮겨진 경우를 과하게 봐준다(그래서 '기준값'도 함께 잰다).
- 기준값(위쪽 한계) = 같은 방법을 입력 D 화면 자체에 한 값. 생성 결과가 이 값에 가까우면 음식 모양을 지킨 것.
- S3: 프레임마다 IoU, 정답 면적 < 50 화소(입력 크기 기준, 손목에서 음식이 화면 밖)인 프레임은 뺀다. 중앙값·사분위.
- S4: 마지막 프레임(t129) 정답 조각(연결 성분, 입력 크기 기준 ≥ 8 화소)마다 SAM 상자 → 조각 IoU·무게중심 어긋남(입력 화소).
  조각 수 = 정답 조각 가운데 생성 마스크가 IoU ≥ 0.5 로 맞은 수.  '같음' = 모든 조각 IoU ≥ 0.5 이고 무게중심 어긋남 ≤ 2 입력 화소.
  python eval_t2.py --gen_dir /content/st_out --inputs /content/st_r1 [--jobs jobs.json] --out /content/st_out/eval_t2
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np


def frames(p):
    c = cv2.VideoCapture(str(p)); out = []
    while True:
        ok, f = c.read()
        if not ok:
            break
        out.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    return out


def iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else float("nan")


def box(m, pad=0.10):
    ys, xs = np.nonzero(m)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    dx, dy = max(2, (x1 - x0) * pad), max(2, (y1 - y0) * pad)
    H, W = m.shape
    return [max(0, x0 - dx), max(0, y0 - dy), min(W - 1, x1 + dx), min(H - 1, y1 + dy)]


def sam_mask(model, img, b):
    r = model(img, bboxes=[b], verbose=False)[0]
    if r.masks is None or len(r.masks.data) == 0:
        return np.zeros(img.shape[:2], bool)
    m = r.masks.data[0].cpu().numpy() > 0.5
    if m.shape != img.shape[:2]:
        m = cv2.resize(m.astype(np.uint8), img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 0
    return m


def score(model, vid, alpha, min_area_in=50, piece_min_in=8):
    H, W = vid[0].shape[:2]
    ah, aw = alpha[0].shape[:2]
    s = (W / aw) * (H / ah)
    ious, kept = [], 0
    for t, (g, a) in enumerate(zip(vid, alpha)):
        gt_in = a[..., 0] > 127
        if gt_in.sum() < min_area_in:
            continue
        gt = cv2.resize(a[..., 0], (W, H), interpolation=cv2.INTER_LINEAR) > 127
        ious.append(iou(sam_mask(model, g, box(gt)), gt)); kept += 1
    # S4 마지막 프레임 조각
    a = alpha[len(vid) - 1][..., 0] > 127
    n, lab, st, cen = cv2.connectedComponentsWithStats(a.astype(np.uint8))
    pieces = []
    g = vid[-1]
    for k in range(1, n):
        if st[k, cv2.CC_STAT_AREA] < piece_min_in:
            continue
        gt_in = lab == k
        gt = cv2.resize(gt_in.astype(np.uint8) * 255, (W, H), interpolation=cv2.INTER_LINEAR) > 127
        m = sam_mask(model, g, box(gt, 0.25))
        cy, cx = np.argwhere(m).mean(0) if m.any() else (np.nan, np.nan)
        gy, gx = np.argwhere(gt).mean(0)
        off = float(np.hypot((cx - gx) * aw / W, (cy - gy) * ah / H))
        pieces.append({"area_in": int(st[k, cv2.CC_STAT_AREA]), "iou": round(iou(m, gt), 3), "centroid_off_in_px": round(off, 2)})
    ok = [p["iou"] >= 0.5 for p in pieces]
    q = np.nanpercentile(ious, [25, 50, 75]) if ious else [np.nan] * 3
    return {"frames_used": kept, "frames_total": len(vid), "iou_q25": round(float(q[0]), 3), "iou_median": round(float(q[1]), 3),
            "iou_q75": round(float(q[2]), 3), "pieces_gt": len(pieces), "pieces_matched": int(sum(ok)),
            "pieces_same": bool(pieces) and all(ok) and all(p["centroid_off_in_px"] <= 2 for p in pieces), "pieces": pieces}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_dir", required=True); ap.add_argument("--inputs", required=True)
    ap.add_argument("--jobs", default=None); ap.add_argument("--out", required=True)
    ap.add_argument("--sam", default="sam2.1_b.pt")
    a = ap.parse_args()
    from ultralytics import SAM
    model = SAM(a.sam)
    inp = Path(a.inputs); jobs = json.load(open(a.jobs or inp / "jobs.json"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res, refs = {}, {}
    for j in jobs:
        if j["test"] != "T2":
            continue
        alpha = frames(inp / j["alpha"])
        g = Path(a.gen_dir) / j["name"] / "vision.mp4"
        if not g.exists():
            cand = sorted(Path(a.gen_dir).rglob(f"{j['name']}*.mp4")); g = cand[0] if cand else None
        if g is None:
            res[j["name"]] = {"error": "결과 영상 없음"}; continue
        vid = frames(g)[: len(alpha)]
        res[j["name"]] = score(model, vid, alpha) | {"gen": str(g), "size": list(vid[0].shape[1::-1])}
        print(j["name"], {k: res[j["name"]][k] for k in ("iou_median", "pieces_gt", "pieces_matched", "pieces_same")}, flush=True)
        view = "top" if "_top_" in j["name"] else "wrist"
        if view not in refs:
            d = frames(inp / j["vision"])
            refs[view] = score(model, [cv2.resize(f, vid[0].shape[1::-1], interpolation=cv2.INTER_CUBIC) for f in d], alpha)
            print("기준값(D 입력)", view, {k: refs[view][k] for k in ("iou_median", "pieces_gt", "pieces_matched")}, flush=True)
    json.dump({"results": res, "reference_D_input": refs}, open(out / "t2_metrics.json", "w"), ensure_ascii=False, indent=1)
    print("T2_EVAL_DONE", out / "t2_metrics.json")


if __name__ == "__main__":
    main()
