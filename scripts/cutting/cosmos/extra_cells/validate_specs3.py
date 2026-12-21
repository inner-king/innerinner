"""Cosmos 3 설정 파일(spec3_*.json)을 실제 프레임워크 인자 검사기(OmniSampleOverrides, 모르는 항목은 거절)로 검사한다(10-15)."""
import json, sys
from pathlib import Path
sys.path[:0] = [sys.argv[1]]
from cosmos_framework.inference.args import OmniSampleOverrides
from cosmos_framework.inference.common.args import _from_file
for p in sys.argv[2:]:
    try:
        o = _from_file(OmniSampleOverrides, Path(p), {})[0]
        d = o.model_dump(mode="json", exclude_none=True)
        print("OK ", p, {k: d.get(k) for k in ("name", "model_mode", "resolution", "aspect_ratio", "num_frames", "fps", "num_steps", "num_video_frames_per_chunk")},
              {k: d[k] for k in ("edge", "blur", "depth", "seg") if k in d})
    except Exception as e:
        print("ERR", p, str(e)[-600:])

# 검사용 환경 만들기(10-15, 약 5GB — torch 때문): uv venv --python 3.13 c3val && uv pip install --python c3val/bin/python pydantic nvidia-ml-py
#   typing_extensions tyro loguru omegaconf attrs cattrs torch iopath numpy termcolor multi-storage-client boto3 imageio pandas wandb
# 실행: cd <cosmos-framework 사본(커밋 7cfaf78)> && c3val/bin/python validate_specs3.py . data/cosmos/ep*/spec3_*.json
