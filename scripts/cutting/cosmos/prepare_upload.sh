#!/bin/bash
# Cosmos-Transfer 시험 묶음 만들기(10-14): data/cosmos/<EP> 의 Cosmos 입력(rgb·depth·seg mp4, spec JSON, meta, 미리보기) + Colab 도우미
# (cosmos_colab.py) → outputs/cosmos_upload/<EP>_cosmos_inputs.zip, 노트북도 같은 곳에 복사.
# Drive 에 올리기: 쓰기 권한 rclone 원격을 DST 로 주면 올린다(예: DST=gdrive_up:cutting-vla/cosmos). 지금 원격 gdrive: 는 읽기 전용(drive.readonly)이라
# 올리기는 안 되고 받기만 된다 → DST 가 없으면 브라우저로 올리는 방법을 출력한다.
#   bash scripts/cutting/cosmos/prepare_upload.sh            (EP=ep011 기본)
#   EPS="ep004 ep031 ep121" NAME=heldout3 bash scripts/cutting/cosmos/prepare_upload.sh   (여러 시연을 한 묶음으로, 10-15)
set -euo pipefail
cd "$(dirname "$0")/../../.."
EP=${EP:-ep011}
EPS=${EPS:-$EP}
NAME=${NAME:-$EP}
OUT=outputs/cosmos_upload
for e in $EPS; do
  [ -f data/cosmos/$e/meta.json ] || { echo "data/cosmos/$e/meta.json 없음 → 먼저 scripts/cutting/cosmos/export_inputs.py --ep"; exit 1; }
done
python3 scripts/cutting/cosmos/make_notebook.py > /dev/null
python3 scripts/cutting/cosmos/make_notebook2.py > /dev/null
mkdir -p $OUT
python3 -I - "$OUT/${NAME}_cosmos_inputs.zip" $EPS <<'PY'
import json, sys, zipfile
from pathlib import Path
dst, eps = Path(sys.argv[1]), sys.argv[2:]
n_files = 1
with zipfile.ZipFile(dst, "w", zipfile.ZIP_STORED) as z:          # mp4 는 이미 압축돼 있어 그대로 담는다
    for ep in eps:
        src = Path("data/cosmos") / ep
        meta = json.loads((src / "meta.json").read_text())
        names = ["rgb.mp4", "depth.mp4", "seg.mp4", "meta.json", "preview.jpg"] + meta["specs"] + meta.get("specs3", []) + meta.get("specs25x", [])
        for n in names:
            z.write(src / n, f"{ep}/{n}")
        n_files += len(names)
    z.write("scripts/cutting/cosmos/cosmos_colab.py", "cosmos_colab.py")
print(f"{dst} {dst.stat().st_size / 1e6:.1f}MB: {n_files}개 파일")
PY
cp scripts/cutting/cosmos/cosmos_transfer_colab.ipynb scripts/cutting/cosmos/cosmos_session2_colab.ipynb $OUT/
md5sum $OUT/${NAME}_cosmos_inputs.zip $OUT/cosmos_transfer_colab.ipynb $OUT/cosmos_session2_colab.ipynb
if [ -n "${DST:-}" ]; then
  rclone copy $OUT "$DST" --include "${NAME}_cosmos_inputs.zip" --include cosmos_transfer_colab.ipynb --progress
  rclone md5sum "$DST" --include "${NAME}_cosmos_inputs.zip" --include cosmos_transfer_colab.ipynb
else
  echo "브라우저로 올리기: drive.google.com → 내 드라이브 → cutting-vla → cosmos 폴더(없으면 만들기)에 위 두 파일을 끌어다 놓기."
  echo "노트북은 Drive 에서 cosmos_transfer_colab.ipynb 를 두 번 눌러 'Google Colaboratory 로 열기'(또는 Colab 의 파일 → 노트북 업로드)."
fi
