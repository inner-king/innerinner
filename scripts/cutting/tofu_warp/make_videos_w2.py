"""[12-10] w2(두부 Warp MPM: 부침용 단단함 + 칼 관통 방지) 학습 데이터 판을 H.264 영상으로 만든다(실제 속도 10 fps).

실행: ${PYTHON:-python3} reports/90_tofu_warp/videos_w2/make_videos_w2.py [ep0117 ep0129 ...]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "data/tofu_warp/episodes_w2"
OUT = Path(__file__).resolve().parent
FONT = "/usr/share/fonts/truetype/nanum/NanumBarunGothicBold.ttf"
W, H, BAR = 960, 540, 84
ZOOM, ZOOM_SIZE = (360, 160, 760, 480), (480, 384)
DEFAULT = ["ep0117", "ep0129", "ep0105", "ep0107", "ep0138"]
PH = {"approach": "다가가기", "start": "시작 자세", "tilt": "칼 기울이기", "push": "누르기", "saw": "톱질", "rock": "앞뒤 흔들기",
      "up": "빼 올리기", "lift": "들기", "move": "옆으로 옮기기", "rest": "쉬기"}
KIND = {"thick": "두껍게", "thin": "얇게"}

f_big = ImageFont.truetype(FONT, 24)
f_mid = ImageFont.truetype(FONT, 21)


def make(ep):
    d = SRC / ep
    m = json.load(open(d / "meta.json"))
    w = m["warp"]
    st = [json.loads(l) for l in open(d / "states.jsonl")]
    th = " · ".join(f"{t:.2f}" for t in m["thick_real_cm"])
    n = sum(c for _, c in w["pieces_200"])
    L = m["tofu_real_m"][0] * 100
    got = sorted(round(c / n * L, 2) for _, c in w["pieces_200"])
    rel = [((y - m["tofu_yaw_deg"] + 180) % 360) - 180 - 90 for y in m["yaw_deg"]]
    head = (f"[w2] seed {m['seed']} · {KIND[m['kind']]} 계획 {th} cm · 조각(크기순) {' · '.join(f'{g:.2f}' for g in got)} cm · "
            f"칼 각도 {' · '.join(f'{r:+.0f}°' for r in rel)} · DART {'있음' if m['dart'] else '없음'} · "
            f"다시 썰기 {'·'.join('예' if r else '아니오' for r in m['recut'])}")
    if m["kind"] == "thin":
        se = m["stuck_end"]
        head += f" · 끝 붙음 {'·'.join(f'{x * 100:.0f}%' for x in se[:2])}"
    out = OUT / f"{ep}_{m['kind']}{'_dart' if m['dart'] else ''}.mp4"
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{2 * W}x{H + BAR}", "-r", "10",
           "-i", "-", "-c:v", "libx264", "-crf", "23", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i, s in enumerate(st):
        canvas = Image.new("RGB", (2 * W, H + BAR), (24, 24, 24))
        top0 = Image.open(d / "top" / f"{i:04d}.jpg").convert("RGB")
        top = top0.resize((W, H), Image.LANCZOS)
        wr = Image.open(d / "wrist" / f"{i:04d}.jpg").convert("RGB").resize((W, H), Image.LANCZOS)
        canvas.paste(top, (0, BAR))
        canvas.paste(wr, (W, BAR))
        zoom = top0.crop(ZOOM).resize(ZOOM_SIZE, Image.LANCZOS)
        zx, zy = W - ZOOM_SIZE[0] - 6, BAR + 6
        canvas.paste(zoom, (zx, zy))
        dr = ImageDraw.Draw(canvas)
        dr.rectangle([zx - 2, zy - 2, zx + ZOOM_SIZE[0] + 1, zy + ZOOM_SIZE[1] + 1], outline=(255, 255, 255), width=2)
        dr.text((zx + 8, zy + ZOOM_SIZE[1] - 30), "두부 확대", font=f_mid, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        dr.text((12, 8), head, font=f_big, fill=(255, 255, 255))
        name = s["phase"].rstrip("0123456789")
        k = s["phase"][len(name):]
        ph = PH.get(name, name) + (f" (칼질 {int(k) + 1})" if k else "")
        dr.text((12, 46), f"{s['t']:5.1f} 초  {ph}  · 칼 힘 {np.linalg.norm(s.get('knife_force_N') or [0, 0, 0]):.1f} N", font=f_mid, fill=(255, 230, 120))
        dr.text((520, 46), f"지시문: {m['task']}", font=f_mid, fill=(190, 190, 190))
        dr.text((12, H + BAR - 36), "탑뷰", font=f_mid, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        dr.text((W + 12, H + BAR - 36), "손목 카메라", font=f_mid, fill=(255, 255, 255), stroke_width=2, stroke_fill=(0, 0, 0))
        p.stdin.write(np.asarray(canvas).tobytes())
    p.stdin.close()
    p.wait()
    print(f"저장 {out.relative_to(ROOT)} ({len(st)} 프레임, {len(st) / 10:.1f} 초, {out.stat().st_size / 1e6:.1f} MB)", flush=True)
    return out


if __name__ == "__main__":
    for ep in (sys.argv[1:] or DEFAULT):
        make(ep)
