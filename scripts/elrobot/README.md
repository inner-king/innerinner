# ElRobot in OmniGibson: import scripts

Tools for bringing the NormaCore ElRobot arm (two of them, for the two-arm vegetable-cutting data) into OmniGibson.
Written by coder 2, 2026-11-12. The design (memo `simfoundry_logs/twoarm/elrobot_import/DESIGN_NOTES_ko.md`, coder 1) and the
lead's decisions are recorded in `elrobot_import.yaml`.

## Decisions in the config (lead, 11-12)

- Gripper B′: the two finger joints (`rev_motor_08_1`, `rev_motor_08_2`) are driven directly. The gear `rev_motor_08` is fixed
  and visual only: in the copy its type, axis and limit lines are removed (coder 1's five patches). The two finger `<mimic>`
  tags are removed too, because the OmniGibson gripper code assumes two finger joints and a mimic-dependent joint cannot take
  gains (`joint_prim.py:186–188`).
- Convex collision for all 18 arm and gripper links; `Gripper_Gear_v1_1` has no collider.
- `gripper.eef_link: tool_frame`: the tool-frame link, under `Gripper_Base_v1_1`, at the TCP of research 1 (15 mm behind the
  jaw tips, `Gripper_Base` (0.00157, 0.08853, -0.00019) m; coder 2, 11-13; the earlier pad-tip offset was 12.5 mm further
  along +Y). The Kit conversion does not add it: `finish_asset.py` adds it on CPU after the conversion. The
  importer refuses the config unless the parent, position and orientation are given and the parent is a link of the URDF.
- Visual meshes: `visual_meshes_to_obj` writes an OBJ copy of each STL visual in the work copy, and checks it against the STL
  (counts, bounds, coordinates, the URDF scale, sha256; the table is `run_root/<dataset>/visual_obj_check.json`). The URDF's 38
  STL references (visual and collision of the 19 links) are patched to the OBJ names, and the preview refuses a run where any
  `.stl` would remain. OmniGibson's converter needs `World/mesh` under each visual, which an STL visual does not give.

## Where things live

- Input (read only): `simfoundry_logs/twoarm/elrobot_src/` (URDF and STL, with the manifest beside it).
- Corrected copy used for conversion: `simfoundry_logs/twoarm/elrobot_work/<dataset_name>/` (one copy per dataset name).
- Converted asset (OmniGibson data path, conversion only): `simfoundry_logs/twoarm/elrobot_usd/`.
- Run records (copy manifest, patches, `import_summary.json`): `simfoundry_logs/twoarm/elrobot_runs/`.
- Nothing converted goes into the repository or into `deps/`.
- Tests 1 and 2 use the standard dataset path (`deps/BEHAVIOR-1K/datasets`) and point the ElRobot `usd_path` at the
  absolute path under `elrobot_usd/`, so the table, knife and cucumber come from the standard assets.
- The appdata path is never set by these scripts: every run uses the old clone's default appdata.

## Command line on this machine

Two things are needed for every run here: the simfoundry env's Python by its full path (a bare `python` has no omnigibson),
and `LD_LIBRARY_PATH=/path/to/work/compat_libs/lib` (Isaac Sim 5.1 on Ubuntu 26.04 needs the compat folder). Both go after
`--` in `gpu_run.sh`. Run from the worktree:

```bash
W=/path/to/real2sim/innerinner/.claude/worktrees/codelead-elrobot-import/scripts/elrobot
gpu_run.sh --what "elrobot smoke" --max-min 15 -- \
  env LD_LIBRARY_PATH=/path/to/work/compat_libs/lib /path/to/miniforge3/envs/simfoundry/bin/python -I -B $W/smoke_env.py
gpu_run.sh --what "elrobot import" --max-min 30 -- \
  env LD_LIBRARY_PATH=/path/to/work/compat_libs/lib /path/to/miniforge3/envs/simfoundry/bin/python -I -B $W/import_elrobot.py --config $W/elrobot_import.yaml
```

`gpu_run.sh` must be found on the path or given by its full path. The inspection needs no GPU:
`/path/to/miniforge3/envs/simfoundry-editor/bin/python -I -B $W/inspect_usd.py <asset.usda> --out summary.json`.

## Order of use

1. `python -I -B import_elrobot.py --config elrobot_import.yaml --dry-run`: lists the TBD values and the plan. Starts nothing.
2. The conversion (the GPU command above): the copy is checked by sha256; patches must match exactly; a run folder is never reused.
3. `inspect_usd.py <asset.usda>`: joints, mimic relations, drives, masses, collision shapes and links, as JSON. It runs on CPU
   with usd-core (the `simfoundry-editor` env), so it needs no GPU lock.
4. The smoke test (the GPU command above): starts OmniGibson headless with no scene and prints the package paths, versions and
   the data and appdata defaults. It puts the worktree first on `sys.path` itself and refuses (exit 3) if `simfoundry` does not
   come from the worktree.
5. The finish, in one command (CPU, the simfoundry-editor env): `finish_elrobot.py --run-dir <run folder> --asset-dir <converted
   asset folder> --out-dir <new folder> --config elrobot_import.yaml --filters self_collision_filter.yaml`. It copies the
   asset, restores the unfinished USD from the run folder, and runs in order: `clip_jaw_colliders.py` (the flat pad face),
   `apply_collision_filter.py` (the 8 self-collision pairs), `finish_asset.py` (the tool frame). Each step keeps its own checks,
   backup and summary (under `<run folder>/finish_steps/`). Add `--dry-run` to run the checks without writing anything. The output
   folder must not exist. The 007 final is `elrobot_usd/final/elrobot_b1_007_v3` (11-13; the tool frame at research 1's TCP); its jaw colliders match
   the padfix2 copy (0.0 mm). `_v2` is the pad-tip tool frame and stays as it was.
   `fix_collision_scale.py` is not part of the chain: the premade convex collisions are in metres, so it is not needed.

## GPU rule

`gpu_run.sh` follows the coordinator's protocol (`simfoundry_logs/GPU_LOCK_PROTOCOL.md`) and the lock section of
`run_test6_scene.sh`. It writes the same lock line (holder `코드 리드 (코더 2)`) to both `simfoundry_logs/GPU_LOCK` and
`/path/to/GPU_LOCK`, because the render script, `run_test6_scene.sh` and research 1's scripts read the second one. It refuses
if either file exists, if `nvidia-smi` cannot be read, or if a compute app other than ComfyUI or Ollama is running. Each lock
is taken with `noclobber` and a random token. If the second lock fails, the first is given back (only if it still carries our
token) and the run stops with exit 75. On exit both locks are removed, each only if its token matches, and the job runs under
`timeout` in its own process group.

## Tests

`tests/elrobot/test_elrobot_tools.py` covers the TBD refusal, the source copy, the patch rule, the lock wrapper (with a fake
`nvidia-smi` and temporary lock paths, never the real locks: including the second-lock failure and the release of both locks)
and the USD summary (when usd-core is installed). None of them starts Kit.

## Known points

- The example in `deps/` (`examples/robots/import_custom_robot.py`) calls `import_og_asset_from_urdf` without `dataset_name`,
  which this OmniGibson version (3.8.0) requires. `import_elrobot.py` passes it.
- The helpers the example defines (`find_all_joints`, `find_articulation_root_prim`, …) are not in `asset_conversion_utils` in
  this version. `import_elrobot.py` carries its own copies. The first run stopped on that import (11-12, rc 1, nothing written).
- The second run (002, 11-12 21:40, rc 139) got past the import helpers and failed inside OmniGibson's `convert_urdf_to_usd`:
  the STL visuals give `node_STL_BINARY_` where the converter looks for `World/mesh`, so the first visual (`base_link`) raised
  `Accessed invalid null prim`. The partial output is kept as a failure record at `twoarm/elrobot_failed/elrobot_b1_002/`, outside the data path, so no stage
  reads it from `elrobot_usd/`.
- The tool frame is added on CPU by `finish_asset.py` (usd-core, no Isaac API): a rigid Xform under `Gripper_Base_v1_1`, joined
  by a fixed joint at the config's offset. Before anything is written it checks that the tool frame's world transform equals
  the offset applied to the parent's, that the joint reads back as configured, and that the lowest point does not move. The
  file is backed up first, and a file that already has the link is refused. The Kit version of this step stopped on
  `XFormPrim(prim_path=...)`: this Isaac version's XFormPrim takes `prim_paths_expr`.
- Run 003 (11-12 21:48): the conversion finished (`Conversion complete`), and the Kit tool-frame step then raised `TypeError`.
  The wrapper still reported rc 0, because an exception under Kit exits 0. `import_elrobot.py` now exits 1 on any failure and
  writes `failed.json` in the run folder.
- The smoke run (11-12, 20:47) passed on server3 with `scenes loaded = 0`; its `smoke ok` line was not printed because the print came
  after `og.shutdown()`. The print now comes before the shutdown.
