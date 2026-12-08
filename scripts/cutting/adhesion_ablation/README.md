# Knife-adhesion learning experiment (SmolVLA, closed loop in OmniGibson + Warp MPM)

Question: does a policy trained on demonstrations in which cucumber slices stick to the knife (and are knocked off) do better
where slices really stick? Explanation and results in Korean: [docs/FOOD_CUTTING_PROGRESS_ko.md](../../../docs/FOOD_CUTTING_PROGRESS_ko.md)
sections 7 to 12. Code comments are in Korean (they come from the author's research repository).

**Finished (2026-12-05 19:34 to 12-06 12:52):** `div_chain.sh` evaluated the six trained policies (A0, A1c, A1 × training
seeds 1 and 2) in test scenes they were not trained on — cucumber diameter 24.6–35.4 mm (`L084dia`), front camera moved by up to
3 cm (`L084cam`), cucumber position ±20 mm and yaw ±25° (`L084wide`) — 5 placements × 6 policies × 3 conditions = 90 episodes.
Cutting success was similar for all three arms (new scenes, 30 pairs each: A0 77 %, A1c 83 %, A1 80 %; McNemar p ≥ 0.62).
Only A1 removed slices stuck to the knife (cut + clean knife: A1 40 %, A0 3 %, A1c 0 %; A1 vs A0 p 0.003). The two placements
with yaw outside the training range (−18°, −22.5°) failed for every policy (12/12). Tables: `$REP/results_div/summary.txt`
(`div_eval/div_summary.py`), figures: `div_eval/plot_div_results.py`. Explanation in section 8 of `docs/FOOD_CUTTING_PROGRESS_ko.md`.

**Video audit (2026-12-06 to 12-07, section 9):** the 215 evaluation episodes of sections 7 and 8 were watched and the logs
re-counted (`video_audit/`). Four things the numbers had missed:
1. A rendering bug in the evaluation hid some knife-stuck slices from every camera, including the policy's: rigid pieces that
   received no pre-cut mesh chunk also had their own visual hidden. 20 of A1's 30 "knife not clean" episodes were such invisible
   slices; counting visible slices only, A1's clean-knife rate is 87 % instead of 58 % (an upper bound). The demonstrations were
   not affected (0/200). Fixed in `../food/food_policy_eval.py`: `--hide_all_rigid_visuals 0` (default) hides only the bodies
   that got a mesh chunk, the others show their convex hull and are listed in `handoff.unbound_visible`; `1` is the old behaviour.
2. The cutting judgment looks at the first four slices only, so episodes with 5–6 cuts, or a timeout with the knife inside the
   cucumber, counted as successes. Requiring exactly four slices and four cuts gives A0 68 %, A1c 92 %, A1 87 % (62 pairs;
   A1c vs A0 16:1, p 0.0003). This criterion was made after seeing the results, so it needs a confirmation run.
3. Only A0 paused for more than 4 s between the 2nd and 3rd cut (12 of 58 episodes, A1c 0).
4. A1's knocking shifted the knife in the hand by more than 3 mm in 45 of 60 episodes. With adhesion off (`L0`,
   `l0_tap_eval.sh`, 20 episodes) A1 knocked less than at `L084` on the same placements (mean 0.75 vs 2.40; 15 pairs fewer,
   0 more, sign test p 0.00006): it reacts to the stuck slices, with a habit of about one knock left.

**Adhesion sweep (2026-12-07 13:12 to 22:06, section 10):** `sweep_chain.sh` evaluated the same six policies with less
adhesion than the main experiment — `L0` (adhesion off) and `L060` (3 mm border) — 2 levels × 6 policies × 5 placements =
60 episodes, all with the rendering fix. The script also knows `L084` (main experiment; its old episodes on the same placements
serve as the baseline) and the stronger `L120` and `L200` (postponed); the run limited the levels with `SWEEP_LEVELS="L0 L060"`
in `$ADH/sweep_overrides.sh`. Where slices stick (`L060`) only A1 cleaned the knife (10/10 vs A0 4/10 and A1c 3/10; A1 vs A0
6:0, p 0.031). Where nothing sticks (`L0`) A1 lifted the knife after three cuts in 4 of 10 episodes, while A0 and A1c cut 10/10
(p 0.125; the same pattern appeared in the earlier `L0` run). A1 knocked more the more slices stuck (mean 0.4, 1.0, 2.7 knocks
at `L0`, `L060`, `L084`). Summary: `adh_sweep/sweep_summary.py` (`$REP/adh_sweep/summary.txt`, `episodes.csv`, `adh_sweep.png`).

**New arm A2 (2026-12-07 21:12 to 12-08 12:38, section 11):** `a2_chain.sh` trained SmolVLA on a 50/50 mix of the existing
demonstrations — A0 episodes on the 49 even seeds and A1 episodes on the 50 odd seeds of the 99 placements used for A0, A1 and
A1c (no new simulation, same training settings, A0/A1 shared normalisation) — and evaluated it at `L0` and `L060` like the sweep
(20 episodes). Strict cut + clean knife over both levels: A2 18/20, A1 14, A0 13, A1c 13. A2 never lifted early at `L0` (strict
cut vs A1 6:0, p 0.031), but no pairwise "both" comparison is below 0.05 (A2 vs A0, A1c, A1: p 0.125, 0.062, 0.29), and A2 was
not run at stronger adhesion (`L084` and above).

**Full video audit (2026-12-08, section 12):** all 322 evaluation episodes so far were checked in 112 videos (17 newly rendered
from the saved frames) against the logs (`adh_sweep/video_audit/verify_all_322.py`, then `recheck_1208.py`). The arm
differences above are visible in the videos. A2 did not learn to unstick only when needed: with an empty knife it still moved
to the knocking spot (153–170 mm to the side) in 13 of 13 episodes, like A1 (11/11), while A0 and A1c stayed put; only how often
it knocked depended on stuck slices. A2's removal looked slightly weaker than A1's (knife cleaned in 5 of 7 vs 9 of 9 `L060`
episodes with stuck slices; Fisher p 0.175). Of the 8 episodes where all stuck slices fell without a knock, 5 fell while the
policy was moving the knife (69–93 mm from the handoff point), not at rest. `hand_drift_mm_max` (the summary's drift column)
is how far the knife slid inside the gripper, not a cucumber displacement. The videos are not in this branch; they are on the team
drive under `Inner-King/reports/87_adhesion_ablation/` (`adh_sweep/videos/`, `adh_sweep/video_audit/videos_4arm/` and
`videos_missing/`, and `videos_all/` for every earlier evaluation episode), each folder with an `INDEX.md` or `FILES.md`.

## Arms

| Arm | Demonstrations (100 cucumber placements, four 3 mm slices) |
|---|---|
| A0 | knife adhesion off: slices never stick, no unsticking |
| A1 | adhesion on (water-film strength drawn per episode around the estimate for real cucumber) + knock stuck slices off on the board |
| A1c | the A1 episodes with the unsticking part removed (cutting only, no new simulation) |
| A2 (2026-12-07) | a 50/50 mix of the two above: A0 episodes on the 49 even and A1 episodes on the 50 odd seeds of the 99 shared placements (no new simulation; `a2_chain.sh`). Not the `ARM_R[A2]` of `common.sh`, which was never run |

## Files and order

| Step | Script | What |
|---|---|---|
| settings | `common.sh`, `foods.sh` | arms, test levels (`L0`…`L200`, `L084q`, `L084cam`, `L084wide`, `L084dia`), the cucumber and solver flags, `run_sim`, `wait_gpu` |
| demonstrations | `datagen.sh` | expert cut + unstick episodes per arm (`food_robot_episodes.py --task_kind cut_unstick`), 10 seeds per process, resumable |
| expert reference | `reference.sh` | the scripted expert on the test seeds of each level (upper bound, and the replay check of the evaluation) |
| datasets | `merge_episodes.py`, `build_v2.py`, `encoding.py`, `shared_stats.py` (`build_datasets.sh` = first pilot) | join cut + unstick into one episode, pick paired placements, LeRobot v3 (front and wrist 224 px). v3 encoding: 11 state values (compressed hand position, cuts done, shift since the last cut), actions relative to the hand position at the chunk start; shared normalisation across arms |
| training | `train_local.sh`, `train_rel.py`, `rel_dataset.py` | SmolVLA from `lerobot/smolvla_base`, 25 epochs, batch 16 (lerobot 0.6.1 environment) |
| evaluation | `policy_server.py`, `eval.sh`, `../food/food_policy_eval.py` | the policy server answers every 0.1 s (same protocol as `scripts/cutting/policy/policy_server.py`); one simulator process per episode; `--quat_fix 1` keeps the hand quaternion sign fixed before the knife is lifted; `--hide_all_rigid_visuals 0` (12-07, default) keeps pieces visible that received no mesh chunk |
| results | `analyze.py`; `div_chain.sh`, `div_after.sh`, `div_eval/` | tables of the main experiment; the test-scene evaluation (12-06), its summary (`div_summary.py`) and figures (`plot_div_results.py`) |
| video audit | `video_audit/bind_repro.py`, `video_audit/verify_audit.py`; `l0_tap_eval.sh`, `l0_tap/l0_summary.py` | which rigid pieces got no mesh chunk (invisible) in each episode; the re-counted audit numbers; A1 without adhesion (`L0`) compared pairwise with `L084` |
| adhesion sweep | `sweep_chain.sh`, `adh_sweep/sweep_summary.py`, `adh_sweep/sweep_smoke_check.py` | up to 5 adhesion levels × 6 policies × 5 placements (run: `L0`, `L060`); summary table and figure, including the A2 rows and A2 pairwise comparisons; the automatic check of the first episode |
| mixed arm A2 | `a2_chain.sh`, `server_v2_check.py` | pick the mixed demonstrations, build the v3 dataset, 40-step smoke training and policy-server check, train seeds 1 and 2, evaluate each at the sweep levels, summarise; resumable, settings in `$ADH/a2_overrides.sh` |
| video audit 12-08 | `adh_sweep/video_audit/verify_all_322.py`, `adh_sweep/video_audit/recheck_1208.py` | counts from every evaluation log (strict cut, clean knife, pauses, cut counts, hand path and blade height after the handoff, drops without a knock); then the hand position at each drop, the end of the demonstrations, and paired McNemar tests. Output: `Data/adh_results/video_audit_1208/` |

Environments: `PYB` = the repository's Isaac Sim / OmniGibson python (simulation), `LR` = a separate lerobot 0.6.1 python
(server, conversion, training). Data go to `Data/adh*` and checkpoints to `outputs/adh*` (not committed). The author's runs used a
faster solver copy (`SIMFOUNDRY_FAST3_PATH`, CPU bit-identical, not in this branch); without it the branch solver is used.

```bash
export PYTHONPATH=$PWD PYB=$(which python) LR=/path/to/lerobot-env/bin/python ADH=Data/adh_main
A=scripts/cutting/adhesion_ablation
ARMS="A0 A1" N=100 bash $A/datagen.sh                                   # expert demonstrations (about 7-8 min each on an 8 GB GPU)
for a in A0 A1; do $LR $A/merge_episodes.py merge --src $ADH/runs/$a/c* --out $ADH/merged/$a; done
$LR $A/merge_episodes.py select --dirs $ADH/merged/A0 $ADH/merged/A1 --n 100   # same placements in both arms
$LR $A/build_v2.py --src_adh $ADH --out_adh $ADH --arms A0 A1 --encoding v3     # LeRobot v3 datasets, v3 encoding
$LR $A/shared_stats.py --rel $ADH/lerobot/adh_A0 $ADH/lerobot/adh_A1             # one normalisation for both arms
ARM=A1 SEED=1 ENCODING=v3 STEPS=<frames x 25 / 16> OUT_ROOT=outputs/adh_main bash $A/train_local.sh
MODELS="A0_smolvla_s1 A1_smolvla_s1" LEVELS=L084 N_TEST=20 CKPT_ROOT=outputs/adh_main DEVICE=cpu ENCODING=v3 \
  EXTRA_POLICY="--handoff_rise_any 0.06" SRV_EXTRA="--n_exec_lift 25" bash $A/eval.sh
$LR $A/analyze.py --adh $ADH --out Data/adh_results/results_main --levels L084 --main_level L084
```

A1c: `merge_episodes.py merge --cut_only` on the A1 runs, the A1 accepted placements, `build_v2.py` for A1c and the A1 normalisation.
`build_datasets.sh` is the first pilot path (absolute actions, no encoding).

## Results so far (main experiment, test level L084, 16 placements without the knife-yaw jump × 2 training seeds)

| Policy | Cut four 3 ± 2 mm slices | Knife clean at the end | Both |
|---|---|---|---|
| A0 | 88 % | 6 % | 6 % |
| A1c | 100 % | 0 % | 0 % |
| A1 | 97 % | 72 % | 69 % |

Only A1 removes stuck slices (p < 0.001). The cutting differences are not distinguishable from chance (A1c − A0: p 0.12).
Read with the video audit above (12-07): A1's clean-knife rate was lowered by the rendering bug (visible slices only: 88 %), and
with exactly four slices and four cuts the cutting rates are A0 78 %, A1c 100 %, A1 97 % (A1c vs A0 7:0, p 0.016).
The scripted expert succeeds 10/10 on the same level. Videos and tables: team drive `Inner-King/reports/87_adhesion_ablation/`.
