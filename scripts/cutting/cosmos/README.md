# Cosmos sim-to-real re-rendering (Oct 2026)

Code used to re-render our simulated cucumber-cutting videos with NVIDIA Cosmos so they look like real footage,
while keeping the knife and cut positions from the simulation. All Cosmos runs were done on Colab (A100 80 GB / G4);
the local machine only prepares inputs and checks outputs.

Source: copied from the author's working repository `scripts/vla/cosmos/` (paths in usage strings were changed to
`scripts/cutting/cosmos/`). Comments are in Korean.

## What is here

| Stage | Files | Notes |
|---|---|---|
| 1. Single-video test (Cosmos-Transfer2.5-2B, edge/depth/seg control) | `export_inputs.py`, `prepare_upload.sh`, `make_notebook.py` → `cosmos_transfer_colab.ipynb`, `cosmos_colab.py`, `check_outputs.py` | one demo (135 frames), 720p, about 30 min on A100 80 GB; knife-mark recall 0.892 vs sim 0.894 |
| 2. Second session / model comparison (Transfer2.5 vs Cosmos3-Nano) | `make_notebook2.py` → `cosmos_session2_colab.ipynb`, `make_specs3.py`, `looks.py` | `looks.py` = 6–7 text "kitchen looks" chosen per demo |
| 3. Training-data set (front camera only) | `dataset_inputs.py` (export/pack), `cosmos_dataset.py`, `make_notebook_dataset.py` → `cosmos_dataset_colab.ipynb`, `stream_upload.sh`, `drive_status.py`, `qc_dataset.py`, `build_lerobot_cosmos.py` | chosen setting: Cosmos3-Nano + edge control, 480p, 35 steps; about 1.5 s/frame on A100, 0.93 s/frame on G4; wrist view, joints, actions and instructions stay from sim; output = LeRobot dataset |
| 4. Closed-loop rendering server | `cl_server.py`, `cl_client.py`, `cl_validate.py` | renders the last 25 sim frames to one policy image every 0.4 s during a rollout |
| Misc | `policy_sensitivity.py`, `extra_cells/` (local tests with a fake Cosmos package) | |

## Dependencies not in this branch

- `export_inputs.py` / `dataset_inputs.py export` draw the sim inputs (RGB, depth, segmentation) with our Genesis MPM
  cucumber environment (`cucumber_env.py`, `retarget.py`, `render_surface.py`, package `cutsim`). Those live in the
  older team branch `ers345/sim` of `inner-king/elrobot-digital-twin` (`scripts/vla/`, `scripts/`, `cutsim/`).
  The Colab side (notebooks, `cosmos_colab.py`, `cosmos_dataset.py`, `cl_server.py`) does not need them.
- `cl_validate.py` prints commands for our SmolVLA evaluation script `scripts/vla/eval_2x2.py`, which is not on a team branch; `policy_sensitivity.py` needs `retarget.py` from `ers345/sim` and LeRobot.
- Cosmos itself: `nvidia-cosmos/cosmos-transfer2.5` and the Cosmos3 framework, installed by the notebooks.
  Hugging Face access approval is needed for the gated models (`HF_TOKEN` Colab secret); the safety guardrail stays on.

Paths such as `data/cosmos/...`, `data/sim_demos/...`, `outputs/...` are relative to the repository root and are not
included (data is kept out of git).

## Cosmos3-Nano-Sim-Transfer (2026-12-11)

See [`sim_transfer/`](sim_transfer/README.md): a Colab CLI pipeline and scoring for issue #2. The videos are at https://huggingface.co/datasets/jiu121/cosmos3-sim-transfer-cutting
