#!/usr/bin/env bash
# Training-only L4: miniforge pinned + the lerobot env (same pins as before). Last line LEROBOT-DONE rc=<n>.
# SOURCE: /path/to/simfoundry_logs/research3_tofu_policy/colab/lerobot_only.sh (md5 e655afc03c9f0702641e6f6289e6deb1, research 3's), through
#   /path/to/simfoundry_logs/onearm_dice_policy/train_prep_research2/colab/lerobot_only_r2.sh (md5 e96662502ef00da8e65f4274d764c9ba,
#   research 2's copy that S1 runs): the same installer lines as that copy, so S1 and the full training install the same thing. Changes from
#   the original: the miniforge installer is a named release with its sha256 checked before it runs (the original took `latest`), the
#   unpinned `pip install --upgrade pip` is gone, and the end records conda's and pip's versions. The original is unchanged.
set -u
exec > /content/lerobot_setup.out 2>&1
M=/root/miniforge3
# Miniforge pinned (coordinator 12-02 22:0x): 26.9.4-2 (published 2026-11-06), sha256 from the GitHub release's asset digest.
MF=https://github.com/conda-forge/miniforge/releases/download/26.9.4-2/Miniforge3-26.9.4-2-Linux-x86_64.sh
MF_SHA=bbaf16b3897da24c4be50315934ba74848f617b4495982841d6a0a60e0edbbdf
[ -x $M/bin/mamba ] || { curl -fsSL -o /content/mf.sh $MF && echo "$MF_SHA  /content/mf.sh" | sha256sum -c - && bash /content/mf.sh -b -p $M; } || { echo "LEROBOT-DONE rc=97 miniforge"; exit 97; }
$M/bin/mamba create -y -n lerobot -c conda-forge --override-channels python=3.12 "ffmpeg=7.1"
PY=$M/envs/lerobot/bin/python
$PY -m pip install -q "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
$PY -m pip install -q "lerobot[smolvla,dataset,training]==0.6.1"
$PY -c "import torch, lerobot; print('torch', torch.__version__, torch.cuda.is_available(), '| lerobot', lerobot.__version__)"
rc=$?; $M/bin/conda --version; $PY -m pip freeze > /content/lerobot_pip_freeze.txt
echo "LEROBOT-DONE rc=$rc"
