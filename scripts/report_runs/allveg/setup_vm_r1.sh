#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# On the Colab VM (teammate 12-19, all-veg training for teammate; PLAN_policy_r1_ko.md §1): the 12-10 lerobot env (lerobot_env_1210.sh: python 3.12,
# torch 2.11.0 cu128, lerobot 0.6.1) + diffusers 0.39.0 (the ${SERVER} eval pin) + smolvla_base and the SmolVLM2 processor at the revisions copied to
# ${SERVER} ${HF_HOME} (COPY_LOG_r2_ko.md). HF_HOME=/content/hf_home. Last line of /content/setup_vm.out: SETUP-DONE rc=<n>.
set -u
bash /content/up/lerobot_env_1210.sh; r1=$(tail -1 /content/lerobot_setup.out)
exec >> /content/setup_vm.out 2>&1
echo "lerobot env: $r1"
PY=/root/miniforge3/envs/lerobot/bin/python
$PY -m pip install -q "diffusers==0.39.0"; r2=$?
export HF_HOME=/content/hf_home
$PY - <<'P'; r3=$?
from huggingface_hub import snapshot_download
for repo, rev in [("lerobot/smolvla_base", "5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"),
                  ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", "4cde9d208e19519c36917aa170fffc7e381aa0ad")]:
    p = snapshot_download(repo, revision=rev)
    print("HF", repo, rev, p)
P
$PY -c "import torch, lerobot, accelerate, diffusers; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0), 'bf16', torch.cuda.is_bf16_supported(), 'lerobot', lerobot.__version__, 'accelerate', accelerate.__version__, 'diffusers', diffusers.__version__)"; r4=$?
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; nproc; free -g | head -2; df -h /content | tail -1
rc=0; [[ "$r1" == "LEROBOT-DONE rc=0" ]] || rc=1; for r in $r2 $r3 $r4; do [ $r = 0 ] || rc=1; done
echo "SETUP-DONE rc=$rc"
