#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# On the Colab VM: miniforge + the lerobot env with the servers' pins (python 3.12, ffmpeg 7.1, torch 2.11.0 cu128,
# lerobot 0.6.1). Writes /content/runtime_versions.txt. Last line of /content/lerobot_setup.out: LEROBOT-DONE rc=<n>.
set -u
exec > /content/lerobot_setup.out 2>&1
M=/root/miniforge3
[ -x $M/bin/mamba ] || { curl -fsSL -o /content/mf.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh && bash /content/mf.sh -b -p $M; }
[ -x $M/envs/lerobot/bin/python ] || $M/bin/mamba create -y -n lerobot -c conda-forge --override-channels python=3.12 "ffmpeg=7.1"
PY=$M/envs/lerobot/bin/python
$PY -m pip install -q --upgrade pip
$PY -m pip install -q "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
$PY -m pip install -q "lerobot[smolvla,dataset,training]==0.6.1"
{ $PY -c "import torch, lerobot; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), lerobot.__version__)"; echo "nproc $(nproc)"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; } > /content/runtime_versions.txt
rc=$?
cat /content/runtime_versions.txt
echo "LEROBOT-DONE rc=$rc"
