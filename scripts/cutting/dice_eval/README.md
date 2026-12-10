# Dicing policy evaluation

Runs and summarises the tofu dicing policy evaluation: the repository's CPU policy server (`scripts/cutting/policy/`),
the simulator-side evaluator (`scripts/cutting/tofu_policy_episodes.py --mode policy --dice-eval`), and the summary of
the episodes. The research-3 originals (`scripts/dice_eval.sh`, md5 `cb9b49d4…`; `scripts/dice_eval_summary.py`, md5
`de23baef…`) are unchanged; these copies replace their fixed paths and counts with options.

## Running an evaluation

```
dice_eval.sh --scene DIR --photo FILE --out-root DIR --omnigibson-data DIR \
  --ckpt DIR --variant A|B --name NAME --first SEED --count N --port PORT \
  --k1 K1 --k2 K2 --episode-s S --dx M --robot-standoff M \
  --food-thickness-mm MM --food-thickness-source TEXT --food-density KG_M3 --food-density-source TEXT \
  --food-mass-source TEXT [--server-python PY] [--python PY] [--dry-run] [-- extra tofu flags]
```

- Every number of a run is an option; a missing one is refused (`--help` lists them).
- `--server-python` is the environment that runs the policy server (or set `DICE_SERVER_PYTHON`).
- `--dry-run` prints the server and the runner commands and exits; nothing is started or written.
- Results go to `OUT_ROOT/NAME/`: `ep_<seed>.json` (`outcome.dice` holds the verdict), `NAME.log`, `NAME.server.log`.
- The run needs the simulator (GPU or a headless OmniGibson) and takes minutes per episode; the tests do not run it.

The mode flags (robot side stage 14, food on the board, board levelled, support from the tray) are fixed: they define
the dicing evaluation.

## Summary

```
python scripts/cutting/dice_eval/dice_eval_summary.py "<label>=<run folder>" ...
```

The planned cut count and the expected piece count are read from each episode's `outcome.dice` record
(`planned_cuts`, `expected_pieces`). A run whose episodes disagree on them is refused, and so is an episode that lacks
them: nothing is defaulted to 8 or 25.

## Tests

`tests/test_dice_eval_summary.py`:

- the summary reproduces the recorded 4+4 numbers on the existing research-3 episodes (cuts, pieces, mass CV, ratio range,
  others, force, wall and simulator seconds, basic and strict verdicts); skipped when those folders are not on the machine;
- a run with mixed counts, and an episode without the counts, are refused;
- the run script's dry run prints its commands with the options given; a missing option is refused;
- the research-3 originals keep their recorded md5s.

## Server

The run uses `scripts/cutting/policy/policy_server.py`, which takes the cameras and the tick rate from the episodes
(commits `c2bf3e3`, `7e85173` on `coder1/policy-cameras`, carried on this branch).
