# Tofu-cutting policy tooling

Everything between the episode runner (`scripts/cutting/tofu_policy_episodes.py`) and a trained LeRobot policy:
picking demonstrations, turning them into LeRobot datasets, training on a rented GPU, serving the policy back to the
simulator, and tabulating evaluations. The files sit beside the episode runner because they read its episode files
and speak its policy protocol; a change to either side has to change both.

Two tasks share the tooling: a **single cut** (one stroke through the tofu, two pieces) and **dicing** (K1 + K2 level
strokes in two directions, a grid of cubes).

## Flow

```
tofu_policy_episodes.py --mode expert|dice      scripted demonstrations: ep_<seed>.npz + ep_<seed>.json
        │
select_demos.py / dice_select.py                 one acceptance rule per task -> accepted.txt (npz paths)
        │
npz_to_lerobot.py / dice_to_lerobot.py           LeRobot v3 dataset (state, one image per camera, 9-number action)
        │
lerobot_env.sh, train_act.sh / train_dice.sh     LeRobot 0.6.1 training on a GPU VM (pi05_lora_train.sh: π0.5 LoRA)
        │
policy_server.py                                 serves a checkpoint over a local socket
        │
tofu_policy_episodes.py --mode policy            the simulator asks the server for an action every 0.1 s
        │
eval_summary.py -> results_table.py              success rates with Wilson intervals, edge depth, failure kinds
```

## Episode files (written by the runner, read here)

- `ep_<seed>.npz`:
  - `images_front`, `images_wrist`: (T, 224, 224, 3) uint8, one per policy tick (10 Hz).
  - `state`: (T, 16). Columns 7-15 are the policy's state: two finger widths, then the hand position and quaternion
    in the robot base frame.
  - `cmd`: (T, 9), the commanded end-effector pose per tick: position, then the first two rotation columns.
    The dataset action at tick i is `cmd[i + 1]`.
  - `block`: the tofu box's centre (3), yaw and size (3).
  - Dicing adds `tick_cuts_done`, the finished-cut count per tick.
- `ep_<seed>.json`: the seed, the random draw and the outcome. Dicing adds `dice`, `dice_basic`, `dice_strict`,
  `dice_plan` and `food_params` (mass, thickness and density with their sources).

## Datasets

```bash
python select_demos.py --runs <run dir> [...] --out <sel dir>        # single cut
python dice_select.py <sel dir> <run dir> [...]                       # dicing (strict only)
python npz_to_lerobot.py --list <sel dir>/accepted.txt --root <ds root> --kinds image --skip-ticks 5 --vcodec h264
python dice_to_lerobot.py --list <sel dir>/accepted.txt --root <ds root> --variant A   # base | A | B
# the ElRobot's episodes also need --selection <selection_*.json> (the pick's train set), one of --pad-end-s E | --no-pad-end, and --knife KEY
# (the knife every episode was run with; the tools that read episodes, select_demos / dice_select / the summaries, need it too):
python dice_to_lerobot.py --list <train list> --selection <selection_*.json> --root <ds root> --pad-end-s 30 --knife v4_handmade
```

An ElRobot dataset also gets `meta/elrobot_joint_state.json` (the state's columns), `meta/end_pad.json` (E, the ticks appended to each
episode, their share of the frames) and `meta/episode_sources.json` (each episode's npz, sha256, seed, background and role).

The dicing variants differ only in their inputs, so one set of demonstrations serves all three:
- **A** adds the finished-cut count to the state.
- **B** adds the hand's state 0.5 s and 1 s ago and the wrist image 1 s ago. LeRobot's ACT takes one observation
  step, so the history goes in as extra inputs. `policy_server.py --dice-variant B` rebuilds the same inputs from what
  it is sent.

### Support-height datasets (single cut)

```bash
python npz_to_lerobot.py --list <sel dir>/accepted.txt --root <ds root> --kinds state image --action-height log-support --eps-mm 1.0
python ../tofu_policy_episodes.py --mode policy --action-mode support-log --support-meta <ds root>/tofu_state/meta/support_height.json ...
```

The runner call above uses the default background (the LiDAR kitchen). For another scene, pass `--visual-background none`;
see "Serving and evaluating" below.

The action's z slot becomes u = ln(h + eps), where h is the knife edge's lowest point above the support plane s (the
block's bottom, the solver board plane) at the commanded pose. By default the state is the hand alone (9 entries: two
fingers, hand position, quaternion). `--state-support append` adds s as the last entry (10 entries).
`--drop-near-constant` leaves out the two finger entries as well, which the pose alone (7 entries, 8 with append).

The default leaves s out because s is the same number in every demonstration so far (0.0110437 m): its std is 0, and the
normalizer divides by 1e-8, so a support plane 1 cm higher at serve time becomes an input of about 1e6.

Both sides use `simfoundry/cutting/support_height.py`, and eps must be its `EPS_M` (1.0 mm), or the run stops.
`policy_server.py` reads the last n state entries (n = 9, or 10 with append) and needs no change. The evaluation client
takes the layout from `meta/support_height.json` (`state_support`, `state_dim`, `drop_near_constant`), so it sends exactly the state the policy
was trained on and stops when the length it builds differs. Without `--support-meta` it sends the hand (9). A dataset
whose meta has no `state_support` key was converted before the option existed and reads as append; a meta without
`drop_near_constant` keeps the fingers. The knife is the
episode's own `knife_in_eef` when its JSON has one, else the setup grasp when that explains the edge heights, else a knife
fitted to the folder's first nine unexplained episodes. `meta/support_height.json` records each episode's knife source,
residuals and h range, and each fit. Converting many demonstrations that need a fitted knife requires scipy: install it in
the LeRobot environment (`pip install scipy==1.17.1`, the simfoundry environment's version), or record new demonstrations
whose episode JSON carries `knife_in_eef`. Serve with the same support plane the policy was trained on.

## Training (on a GPU VM, nothing here starts one)

```bash
bash lerobot_env.sh                                              # python 3.12, torch 2.11 cu128, lerobot 0.6.1
bash train_act.sh image <tag> <ds root> 30000 32 --dataset.image_transforms.enable=true
bash train_dice.sh A <tag> <ds root> 50000 32
```

- `LEROBOT_BIN`, `OUT_ROOT` and `MINIFORGE` override the Colab defaults (`/root/miniforge3`, `/content`).
- Single-cut ACT predicts 20 ticks and executes 10. Dicing ACT predicts 40 and executes 20, since one cut takes
  about 2.5 s.
- `pi05_lora_train.sh` fine-tunes π0.5 with LoRA r=16, batch 8 and mean/std normalisation. The default quantile
  normalisation blows up on near-constant state dimensions.
  - The PaliGemma tokenizer is a gated repository. Put it in `HF_HUB_CACHE` beforehand; the script runs offline and
    never needs a token on the VM.

## Serving and evaluating

```bash
python policy_server.py --ckpt <checkpoint>/pretrained_model --port 6000 --device cuda [--dice-variant A|B]
python scripts/cutting/tofu_policy_episodes.py --mode policy --policy-port 6000 --seeds 1000 50 --episode-s 10 \
    <scene arguments, the same as for the demonstrations> --out <eval dir>
```

**Background.** The runner's default background is the packaged 3DGS spec. It fits the LiDAR kitchen scene only, and its two
asset files must be in place (see `docs/BACKGROUND_SWAP.md`). Two recipes:

```bash
# LiDAR kitchen: the default background (3DGS)
python scripts/cutting/tofu_policy_episodes.py --mode policy --policy-port 6000 --seeds 1000 50 --episode-s 10 \
    --scene <LiDAR kitchen folder> --out <eval dir>

# another scene, or results made on the old 5c mesh background: say so with none
python scripts/cutting/tofu_policy_episodes.py --mode policy --policy-port 6000 --seeds 1000 50 --episode-s 10 \
    --scene <other scene folder> --visual-background none --out <eval dir>
```

To reproduce the numbers of checkpoints trained on the old background, use the second recipe, with `--visual-background none`.

**Protocol.** `multiprocessing.connection` on 127.0.0.1, authkey `b"tofu"`.
- `{"cmd": "reset"}` starts an episode.
- `{"cmd": "act", "state", "env_state", "front", "wrist"[, "cuts_done"]}` returns a packed float32 array of 9 numbers.
  A camera is named by its key: `"top"` is the top camera's image. The message names its cameras in a `"cameras"` list
  only when they are not front and wrist. The server takes the checkpoint's camera set and refuses any other with
  `("error", text)`; it never substitutes one camera for another. Clients check for the error reply before they unpack
  an action (`policy_wire.error_text`).
  Arrays travel as `(dtype.str, shape, bytes)`. The wire helpers live in `policy_wire.py` (numpy only).
- The converters read the cameras and their sizes from the episodes (`images_<camera>`), and the LeRobot fps is the
  episodes' `policy_hz` from `setup.json`. `--cameras` picks a subset; `--fps` is accepted only when it equals that rate.

**Smoke tests** need no simulator:
- `server_check.py <port>` checks a running server.
- `dice_server_smoke.py <checkpoint> A|B` starts its own CPU server and checks 12 ticks.

**Evaluation seeds** are 1000-1049, never used for demonstrations.

**Options of the runner that change what is measured**, so report them with the result:
- `--edge-floor-mm X --floor-ref solver|collider`: a rule that keeps the commanded edge X mm above a known board
  height. It is not learnt; report it as a rule.
- `--n-action-steps`: executed actions per predicted chunk, set on the server.
- `--action-mode delta`: the actions are offsets from the current pose.

**Tables.** Run `EVAL_SUMMARY_OUT=<file> python eval_summary.py "<label>"=<merged eval dir>[+<repeat dir>] ...`,
then `python results_table.py <file>`.

## Not here

Checkpoints, datasets, demonstrations, evaluation results, VM session and SSH configuration, and the host-specific
launch scripts. `MANIFEST.md` lists what came in and what stayed out.
