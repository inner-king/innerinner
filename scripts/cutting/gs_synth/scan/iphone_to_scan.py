"""[ours] iPhone LiDAR 녹화(lidar_recorder) → gs_train.py 스캔 형식 (ARKit 자세 그대로, SfM 없음). super에서 실행.

Input : <cap> (frames.jsonl: T camera→world ARKit/OpenGL, K at RGB size; rgb/*.jpg 1920×1440; depth/*.png uint16 mm; conf/*.png)
Steps : 창(--step 프레임)마다 가장 선명한(라플라시안 분산 최대) 프레임 하나 → 960×720으로 줄여 저장;
        카메라→월드 = T·diag(1,−1,−1,1) (OpenCV 축); 초기 점 = 신뢰도 2 뎁스(0.15–2.5 m)를 역투영, 5 mm 복셀 평균
Output: <out>/NNNN_wrist.jpg, samples.jsonl (T_base_link = 카메라→월드, 프레임 = ARKit 월드), cams.json (wrist K, dist 0,
        T_link_cam = I), init.npy (x y z r g b), nomask.png (전부 0 = 마스크 없음)
"""
import argparse, json
from pathlib import Path
import cv2, numpy as np

FLIP = np.diag([1.0, -1.0, -1.0, 1.0])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cap"); ap.add_argument("out")
    ap.add_argument("--step", type=int, default=4); ap.add_argument("--w", type=int, default=960)
    a = ap.parse_args(); cap, out = Path(a.cap), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R = [json.loads(l) for l in open(cap / "frames.jsonl")]
    rows, P, C = [], [], []
    K0 = None
    for k in range(0, len(R), a.step):
        win = R[k:k + a.step]
        sh = []
        for r in win:
            g = cv2.imread(str(cap / "rgb" / f"{r['id']:06d}.jpg"), cv2.IMREAD_REDUCED_GRAYSCALE_4)
            sh.append(cv2.Laplacian(g, cv2.CV_32F).var())
        r = win[int(np.argmax(sh))]
        im = cv2.imread(str(cap / "rgb" / f"{r['id']:06d}.jpg")); s = a.w / im.shape[1]
        im = cv2.resize(im, (a.w, round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        K = np.array(r["K"]).reshape(3, 3).copy(); K[:2] *= s
        K0 = K if K0 is None else K0
        T = np.array(r["T"]).reshape(4, 4) @ FLIP
        i = len(rows); f = f"{i:04d}_wrist.jpg"; cv2.imwrite(str(out / f), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        rows.append({"i": i, "id": r["id"], "T_base_link": T.tolist(), "files": {"wrist": f}, "sharp": float(max(sh)), "K": K.tolist()})
        if i % 5 == 0:
            d = cv2.imread(str(cap / "depth" / f"{r['id']:06d}.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000
            c = cv2.imread(str(cap / "conf" / f"{r['id']:06d}.png"), cv2.IMREAD_UNCHANGED)
            v, u = np.nonzero((c >= 2) & (d > 0.15) & (d < 2.5)); z = d[v, u]
            Kd = K / s * (d.shape[1] / 1920); Kd[2, 2] = 1
            p = np.stack([(u - Kd[0, 2]) * z / Kd[0, 0], (v - Kd[1, 2]) * z / Kd[1, 1], z], 1)
            P.append(p @ T[:3, :3].T + T[:3, 3])
            sm = cv2.resize(im, (d.shape[1], d.shape[0]), interpolation=cv2.INTER_AREA)
            C.append(sm[v, u, ::-1] / 255.0)
    with open(out / "samples.jsonl", "w") as fo:
        for row in rows: fo.write(json.dumps(row) + "\n")
    h = round(1440 * a.w / 1920)
    json.dump({"frame": "opencv", "wrist": {"w": a.w, "h": h, "K": K0.tolist(), "dist": [0, 0, 0, 0], "T_link_cam": np.eye(4).tolist(),
               "source": "ARKit K of the first used frame, scaled"}}, open(out / "cams.json", "w"), indent=1)
    cv2.imwrite(str(out / "nomask.png"), np.zeros((1440, 1920), np.uint8))
    P, C = np.vstack(P), np.vstack(C)
    key = np.floor(P / 0.005).astype(np.int64); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel(); n = cnt.size
    Pm = np.stack([np.bincount(inv, P[:, j], n) for j in range(3)], 1) / cnt[:, None]
    Cm = np.stack([np.bincount(inv, C[:, j], n) for j in range(3)], 1) / cnt[:, None]
    keep = cnt >= 2
    np.save(out / "init.npy", np.hstack([Pm[keep], Cm[keep]]).astype(np.float32))
    lo, hi = np.percentile(Pm[keep], 2, 0), np.percentile(Pm[keep], 98, 0)
    print(f"{len(rows)} views {a.w}×{h}; init {keep.sum()} points; box {lo.round(2).tolist()} – {hi.round(2).tolist()} m")


if __name__ == "__main__":
    main()
