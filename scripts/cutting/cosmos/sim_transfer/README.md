# Cosmos3-Nano-Sim-Transfer test (issue #2, 2026-12-11)

These scripts run [`nvidia/Cosmos3-Nano-Sim-Transfer`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer) on our cutting videos with the official Google Colab CLI. They also score the outputs.
Videos, comparisons and metrics: **https://huggingface.co/datasets/jiu121/cosmos3-sim-transfer-cutting**

| File | Stage | What it does |
|---|---|---|
| `prep_r1.py` | local | Builds `outputs/sim_transfer_r1/` (`inputs/`, `prompts/`, `jobs.json`). T1 = ep011 front view (`data/cosmos/ep011`, exported with the Genesis tools on `ers345/sim`), T2 = teammate D top/wrist renders (`r2b`, from the shared drive), edge/blur, seeds 2025/2026. |
| `prep_pork.py` | local | Adds 4 pork jobs: the top and knife-close cameras of the kitchen pork render, edge/blur, seed 2025. |
| `grab_par.sh` | local | Tries A100 (high-RAM), A100, G4 and H100 in parallel with `colab new`, keeps the first VM it gets and releases any later one. `grab_gpu.sh` does the same one type at a time. |
| `st_colab.py` | Colab VM | Installs cosmos-framework (`uv sync --locked --python 3.13 --group cu130-train`), downloads the model, Nano text tokenizer and Wan2.2 VAE, writes native requests (4k+1 window) and runs the official eager command. Times each sample. |
| `st_job.py` | Colab VM | `nohup` wrapper (`install`/`download`/`run`), so a dropped `colab exec` websocket does not kill the job. |
| `eval_t2.py` | Colab VM (GPU) | T2 silhouette IoU against the D alpha. Uses SAM 2.1 prompted with the ground-truth box, and reports the same method on the D input as a reference. Also gives per-piece IoU at t129. |
| `make_t2_visuals.py`, `make_t2_zoom.py`, `make_pork_visuals.py` | local | Side-by-side videos, zoomed crops and still sheets. |

T1 cut-edge recall uses `../check_outputs.py --gen <dir> --inputs data/cosmos/ep011 --pattern "t1_*.mp4"`.

## Typical flow

```bash
python scripts/cutting/cosmos/sim_transfer/prep_r1.py      # (+ prep_pork.py)
uv tool install google-colab-cli && colab sessions         # first run: browser OAuth
bash scripts/cutting/cosmos/sim_transfer/grab_par.sh       # -> outputs/sim_transfer_r1/cli/WON
C="colab --config outputs/sim_transfer_r1/cli/g_A100hm.json"; S=g_A100hm
tar czf st_r1.tgz -C outputs sim_transfer_r1 && $C upload -s $S st_r1.tgz /content/st_r1.tgz
$C ssh -s $S -- 'cd /content && tar xzf st_r1.tgz && mv sim_transfer_r1 st_r1'
$C upload -s $S ~/.cache/huggingface/token /root/.cache/huggingface/token
$C ssh -s $S -- 'cd /content/st_r1 && (setsid nohup python3 -u st_job.py all > /content/st_out/job.log 2>&1 < /dev/null &)'
# ... later: download /content/st_out/eager/<name>/vision.mp4, then: $C stop -s $S
```

## Pitfalls found (2026-12-11)

- **The current cosmos-framework `main` rejects the official recipe.** Commit `6e79f713` added a check that refuses `--experiment-overrides`, which changes the model config ("Only resolution and precision may differ"). The NVIDIA skill's tokenizer/VAE overrides hit this check. We pinned `9235f7fd` (2026-12-08).
- **`/content` is too shallow for some modules.** A few modules compute `Path(__file__).resolve().parents[7]` at import, which raises IndexError under `/content/cosmos-framework`. `st_colab.patch_shallow_root()` clamps the index.
- `hf_transfer` is not installed in the framework venv, so set `HF_HUB_ENABLE_HF_TRANSFER=0`.
- **Long `colab exec` calls can drop.** Run long jobs with `nohup` through `colab ssh`. `pgrep -f st_job.py` inside a `colab ssh` command matches the ssh command itself, so do not use it as a completion check.
- **Long clips are slower.** With `--kv-cache-inference-size 0` (full history), a 585-frame clip runs at 0.76–0.83 s/frame, against 0.31–0.41 s/frame for 121–135 frames.

## Results (A100 80GB, eager)

- T1: 0.40 / 0.34 s/frame (previous Cosmos3-Nano 35 steps: 1.46 s/frame on A100). Cut-edge recall r3 0.841 / 0.866 (previous 0.892).
- T2: silhouette IoU median 0.86–0.93 in all eight runs; the reference is 0.888 top, 0.914 wrist. Blur on the top view does not draw the cut gaps.
- Not measured: G4 speed (no G4 available), optimized mode.
- Details are in the dataset README above.
