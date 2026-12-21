# ElRobot Tofu Warp MPM Cutting & 3x3 Dicing (`scripts/cutting/tofu_warp/`)

Real-to-sim-to-real tofu cutting pipeline for the 7-DoF ElRobot arm using the SimFoundry Warp MPM solver (`simfoundry/cutting/mpm.py`), film adhesion fixes (`scripts/cutting/food/warp_fixes.py`), per-episode material/shape variation (`food_variation.py`), Gaussian Splatting real-kitchen rendering, and SmolVLA training / closed-loop evaluation.

For detailed Korean progress notes and experiment results, see [docs/FOOD_CUTTING_PROGRESS_ko.md](../../../docs/FOOD_CUTTING_PROGRESS_ko.md) (Sections 13–14).

## Key Improvements (`w1` -> `w2`)

- **Firm pan-frying tofu without speed penalty (`--relax_ratio 0.0`)**: `FIRM_TOFU` relaxed from `26.4 kPa` to `6.6 kPa` (`E/4`, `tau = 2.0 s`) during slow 10–15 s ElRobot cuts. Disabling viscoelastic softening holds full `~26.4 kPa` stiffness with zero `dt` reduction.
- **Impenetrable blade & one-sided film adhesion**:
  - `simfoundry/cutting/mpm.py`: keeps `field_side[f]` across the full blade rectangle when `knife_side == 1` (off by default) and adds optional `cut_only` (default `None`) so carried slices are not re-split.
  - `scripts/cutting/food/warp_fixes.py`: caps inward suction (`p_a <= 350 Pa`), shifts peel holding to `sigma = 80 * wet` and `tau * 2.5` with `adh_one_side=True`, exempts carried slices from `sep_damp` (`sep_active_only=True`), and releases adhesion only for pieces pushed past the blade spine (`spine_below=0.75`, `spine_adh_off=True`) while tipping them outward along `field_side`.
- **Exact 90° perpendicular 3x3 dicing (`gen_dice3x3_w.py`)**: placing a smaller tofu block (`5.1 x 3.3 x 2.2 cm`) at `(0.05, 0.25)` rotated `35°` unlocks a `100°` reachable yaw span (`30°–130°`) under real ElRobot URDF joint limits, enabling 4 exact 90° cuts (`125°` x2 -> `35°` x2 -> 9 cubes, `0.00 mm` cutting IK error, `0` straddling particles, small diced cubes sticking visibly to the blade).

## Files

| File | Role |
|---|---|
| `warp_tofu.py` | `WarpTofu` wrapper (FK-to-real scaling, `auto_cut`, `cut_eligible`, blade-straddle detector) |
| `gen_tofu_episode_w.py` | Full episode generator (`thick` 3 slabs & `thin` 2 slices, DART, recut, GS top/wrist rendering) |
| `gen_dice3x3_w.py` | 90° perpendicular 3x3 dicing demo generator (4 cuts -> 9 cubes + H.264 showcase export) |
| `render_w.py` | Per-piece lattice density normals & GS renderer shared by generation and closed-loop eval |
| `qc_episodes_w.py` | Quality gate (IK, flip-flop, approach speed, cut completion, plane deviation, wall band, straddle check) |
| `prescreen_w.py` | Fast CPU IK pre-screening for candidate seeds |
| `closed_loop_w.py`, `run_closed_loop_w.sh`, `summarize_cl_w.py` | Closed-loop SmolVLA evaluation in Warp MPM |
| `train_w.sh`, `gen_batch_w.sh`, `run_w2_pipeline.sh` | Batch generation, LeRobot conversion, SmolVLA training, and eval pipeline |
| `make_videos_w2.py` | H.264 visualization video builder with zoomed tofu inset and force/phase overlay |
| `vla/` | SmolVLA policy server (`policy_server_tofu.py`), offline eval, and Colab helpers |
| `../tofu_gs/` | ElRobot FK/IK (`robot.py`), LeRobot conversion/verification, background/wrist calibration helpers |

## Example Commands

```bash
# Single thin w2 episode
python3 scripts/cutting/tofu_warp/gen_tofu_episode_w.py --out data/tofu_warp/episodes_w2/ep0117 --seed 117

# 90-degree 3x3 dicing proof-of-concept (CPU IK check, then GPU sim + H.264)
python3 scripts/cutting/tofu_warp/gen_dice3x3_w.py --out reports/dice3x3/ep0301 --seed 301 --plan_only
python3 scripts/cutting/tofu_warp/gen_dice3x3_w.py --out reports/dice3x3/ep0301 --seed 301

# Quality filter -> LeRobot -> SmolVLA -> closed-loop evaluation
bash scripts/cutting/tofu_warp/run_w2_pipeline.sh
```
