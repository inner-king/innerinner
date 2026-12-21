"""오브젝트 합성(Hunyuan) 패널: innerinner SimFoundry A_reconstruction 결과(LiDAR 부엌, 두부 = iter_8)에서 뽑음.
  ~/.venvs/kbdviz/bin/python3 scen_render/paper_fig/make_obj_panels.py   (먼저 render_mesh.py 로 img/hy_* 렌더)
입력: hunyuan_src/ (super ~/dl/lidar_rerun_preview/.../lidar_kitchen_preview_full 의 s5 · s6 · s7 일부)
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

H = Path(__file__).resolve().parent; S = H / "hunyuan_src"; O = H / "img"


def crop_alpha(im, pad=6):
    a = np.array(im.getchannel("A")) > 8; ys, xs = np.nonzero(a)
    return im.crop((max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad, im.width), min(ys.max() + pad, im.height)))


# 입력 프레임 + 두부 마스크 윤곽(주황)
src = Image.open(S / "source_padded_resized.png").convert("RGB")
m = Image.open(S / "mask8.png").convert("L").point(lambda v: 255 if v > 127 else 0)
edge = m.filter(ImageFilter.FIND_EDGES).filter(ImageFilter.MaxFilter(7))
src.paste(Image.new("RGB", src.size, (255, 122, 26)), mask=edge)
src.resize((592, 432), Image.LANCZOS).save(O / "obj_frame.jpg", quality=88)
# 같은 프레임에서 두부를 지운 결과(지우기 모델) — 배경 정리
Image.open(S / "removed8.png").convert("RGB").resize((592, 432), Image.LANCZOS).save(O / "obj_removed.jpg", quality=88)
# 잘라낸 두부(원본 화소) · 보정된 물체 그림(s6)
for src_, dst in [(S / "s5/iter_8.png", "obj_cut.png"), (S / "s6/iter_8_transparent.png", "obj_up.png")]:
    im = crop_alpha(Image.open(src_).convert("RGBA")); im.thumbnail((360, 360)); im.save(O / dst); print(dst, im.size)
for f in sorted(O.glob("hy_*.png")):
    im = crop_alpha(Image.open(f).convert("RGBA")); im.save(f); print(f.name, im.size)
