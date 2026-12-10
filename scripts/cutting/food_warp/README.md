# Potato & Raw Pork Warp MPM + Colab Pipeline (`scripts/cutting/food_warp/`)

Warp MPM cutting data generation, LeRobot conversion, Colab L4 SmolVLA training, and closed-loop simulation evaluation for potato (slicing -> julienne) and raw pork (slicing) on ElRobot.

For detailed Korean progress notes and experiment results, see [docs/FOOD_CUTTING_PROGRESS_ko.md](../../../docs/FOOD_CUTTING_PROGRESS_ko.md) (Section 15).

## Files

| File | Role |
|---|---|
| `warp_food.py` | `WarpFood` wrapper over `MPMCuttingSim` for potato and raw pork presets (with optional film adhesion) |
| `gen_food_episode_w.py` | Episode generator supporting potato slice/julienne and raw pork slice with `food_variation` and DART |
| `render_sim.py`, `food_colors.py` | Clean simulation-scene renderer (board, counter, knife, arm, per-piece normals) and food palette |
| `qc_food.py` | Quality gate for potato slice/julienne and raw pork episodes |
| `to_lerobot_food.py` | Converts QC-passing episodes into a multi-task LeRobot dataset |
| `closed_loop_food.py` | Closed-loop SmolVLA evaluation with cut-through and slice-width judging |
| `food_colab.py`, `gen_worker.py`, `food_keepalive.py`, `make_food_notebook.py`, `upload_food.sh` | Colab L4 batch generation, training, and evaluation orchestration helpers |

## Example Commands

```bash
# Single potato episode (slice -> julienne)
python3 scripts/cutting/food_warp/gen_food_episode_w.py --food potato --out data/food_warp/potato_ep0001 --seed 1

# Single raw pork episode
python3 scripts/cutting/food_warp/gen_food_episode_w.py --food pork --out data/food_warp/pork_ep0000 --seed 0

# QC & LeRobot conversion
python3 scripts/cutting/food_warp/qc_food.py data/food_warp/episodes data/food_warp/keep
```
