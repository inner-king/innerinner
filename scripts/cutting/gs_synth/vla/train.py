import subprocess, shlex
cmd = """cd /content && rm -rf /content/outputs/smolvla_tofu && nohup lerobot-train \
 --policy.path=lerobot/smolvla_base \
 --dataset.repo_id=local/tofu_slice --dataset.root=/content/tofu_lerobot \
 --rename_map='{"observation.images.top": "observation.images.camera1", "observation.images.wrist": "observation.images.camera2"}' \
 --policy.empty_cameras=1 \
 --batch_size=64 --steps=20000 --save_freq=5000 --log_freq=100 --num_workers=8 \
 --output_dir=/content/outputs/smolvla_tofu --job_name=smolvla_tofu \
 --policy.device=cuda --policy.push_to_hub=false --trackio.enable=false \
 > /content/train.log 2>&1 & echo $! > /content/train.pid"""
subprocess.run(cmd, shell=True)
print("launched")
