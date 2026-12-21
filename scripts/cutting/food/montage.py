"""영상 여러 개를 격자로 붙이고 칸마다 한글 이름표를 단다(11-12 채소·접착 비교 영상용).

  python scripts/cutting/food/montage.py out.mp4 --cols 2 --title "제목" a.mp4:"이름 A" b.mp4:"이름 B" ...
길이가 다르면 짧은 영상은 마지막 장면을 이어 붙인다. --stills t1,t2,... 를 주면 그 시각(초) 장면을 한 장 사진(jpg)으로도 저장.
"""
import argparse
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = "/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf"


def read_frames(path):
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def label(img, text, size=22, pos=(10, 8)):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, size)
    x, y = pos
    l, t, r, b = d.textbbox((x, y), text, font=f)
    d.rectangle((l - 6, t - 4, r + 6, b + 4), fill=(0, 0, 0))
    d.text((x, y), text, font=f, fill=(255, 255, 255))
    return np.asarray(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("items", nargs="+", help="영상경로:이름표")
    ap.add_argument("--cols", type=int, default=2)
    ap.add_argument("--title", default=None)
    ap.add_argument("--fps", type=float, default=25.0)
    ap.add_argument("--stills", default=None, help="이 시각들(초, 쉼표)의 장면을 <out>_stills.jpg 로")
    ap.add_argument("--tile", default=None, help="칸 크기 W,H(화소). 없으면 첫 영상 크기")
    args = ap.parse_args()
    vids, names = [], []
    for it in args.items:
        p, _, nm = it.partition(":")
        vids.append(read_frames(p))
        names.append(nm)
    H, W = vids[0][0].shape[:2]
    if args.tile:
        W, H = (int(v) for v in args.tile.split(","))
    n = max(len(v) for v in vids)
    cols = args.cols
    rows = (len(vids) + cols - 1) // cols
    th = 44 if args.title else 0
    out = Path(args.out)
    cont = av.open(str(out), "w")
    st = cont.add_stream("libx264", rate=int(args.fps))
    st.width, st.height, st.pix_fmt = W * cols, H * rows + th, "yuv420p"
    st.options = {"crf": "20", "preset": "medium"}
    want = [] if not args.stills else [int(round(float(t) * args.fps)) for t in args.stills.split(",")]
    stills = {}
    for k in range(n):
        canvas = np.full((H * rows + th, W * cols, 3), 255, np.uint8)
        if args.title:
            canvas[:th] = label(np.full((th, W * cols, 3), 0, np.uint8), args.title, size=24, pos=(12, 8))
        for i, (v, nm) in enumerate(zip(vids, names)):
            fr = v[min(k, len(v) - 1)]
            if fr.shape[:2] != (H, W):
                fr = np.asarray(Image.fromarray(fr).resize((W, H)))
            r, c = divmod(i, cols)
            canvas[th + r * H: th + (r + 1) * H, c * W:(c + 1) * W] = label(fr, nm) if nm else fr
        tsec = k / args.fps
        stamp = label(canvas, f"{tsec:4.1f} s", size=18, pos=(W * cols - 90, th + 8))
        for pk in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(stamp), format="rgb24")):
            cont.mux(pk)
        if k in want:
            stills[k] = stamp
    for pk in st.encode():
        cont.mux(pk)
    cont.close()
    if stills:
        imgs = [stills[k] for k in sorted(stills)]
        Image.fromarray(np.concatenate(imgs, 0)).save(out.with_name(out.stem + "_stills.jpg"), quality=88)
    print(f"{out}: {n} 프레임, {cols}x{rows}")


if __name__ == "__main__":
    main()
