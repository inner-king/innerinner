# T2 copy: the undefined names (F821), their uses, and a resolution per name

Made by reading `ruff check --select F821` on episode_t2.py against the block markers and EPISODE_T2_BLOCKS.md. 52 uses of 35 names. A use on an outside line (T1's own line, copied exactly) cannot be changed by the copy: its name must be defined by a block or the block that owns the line must change.

Status after the resolutions of 2026-11-15 (see the commit that makes them): resolved and removed from this table: `CORNER`, `LEFT_GEAR`, `clean`, `dart`, `exe`, `hold0`, `layout_sha256`, `out`. CORNER = 64 and LEFT_GEAR = left_gear_of_rows(plan) and layout_sha256 are set in block 16 (batch reading), the press-plan locals in block 53 from v1_plan, and `out` is covered by block 66 (its last line, 1593, was left outside the block; the copy no longer has it). The import of t2_episode_loop moved to block 16. Undefined names left: 35 uses, the rest of the list below.

| name | uses | copy blocks (or outside line) | T1 definition | proposed resolution |
|---|---:|---|---|---|
| `knife_blade` | 2 | #65 knife blade low (M); #8 knife blade samples (M) | T1 import (block #4 tofu spec imports, M) | import in the copy's import block (#4's body: add the import; it is a T1 module) |
| `plan_gap` | 2 | #52 camera guard (B) | T1 import (block #4, M) | import in #4's body (T1 module) |
| `geom_steps` | 2 | #85 joint limits (C) | T1 #53 press plan (M) | the press record's per-step list: unused in T2 (the RunState carries the steps); used by #85 joint limits (C): #85 becomes B |
| `press_gates` | 2 | #85 joint limits (C) | T1 import (block #5, I) | import in #4's body (T1 module) |
| `record_errors` | 2 | #89 bolster path record (B); #90 cut face picture (B) | T1 #53 press plan (M) | the loop's record_errors (LoopResult.record_errors) after the run; #89/#90 read it: they become B |
| `arrays` | 2 | #92 five ticks png (C); outside, line 1462 | T1 #91 episode record (B, missing) and #92 five ticks png (C) | from build_episode_record's arrays (the record call in #91, M) |
| `effort_over_time` | 2 | outside, line 1509 | T1 #91 episode record's rec_out (B) | from the record's effort (#91, M) |
| `elrobot_kin` | 1 | #34 press camera point (B) | T1 import (block #4, M) | import in #4's body (T1 module, copied verbatim) |
| `q_h30` | 1 | outside, line 934 | T1 #22 slice pose (M): episode_poses['h30'] | the T2 layout's h30 pose (t2_layout.load_t2_layout) in #22's body |
| `tofu_plan` | 1 | #45 left camera pose (B) | T1 import (block #5 press imports, I) | import in the copy's import block (T1 module); #5 stays I, the import moves to #4's body |
| `q_h0_rep` | 1 | outside, line 1039 | T1 #22 slice pose (M): episode_poses['h0'] | the T2 layout's h0 pose in #22's body |
| `clearance` | 1 | #52 camera guard (B) | T1 #51 press plan and targets (B): ExactClearance | T2: the exact two-arm distance (t2_two_arm_gap); #51's B body defines it |
| `place_cuc` | 1 | outside, line 1349 | T1 #49 tofu box docstring (D): the box's placement | the box is dropped (MPM food): the use in #52 camera guard (B) changes to the T2 surfaces, no name |
| `keys` | 1 | outside, line 1378 | T1 #70 press keys (D) | #70 is D: the key list of the T1 record; the copy's use (line 1378) changes or moves |
| `coupler` | 1 | #118 O ports (M) | not in T1: the T2 coupler (TwoToolStepCoupler) | #118 O ports (M) defines it (the coupler the ports use) |
| `solver` | 1 | #118 O ports (M) | not in T1: the T2 MPM solver | #118 O ports (M) defines it (build_run_solver's solver) |
| `ticks` | 1 | #92 five ticks png (C) | T1 #91 episode record (B) and #89 bolster path (B) | from the record's montage ticks (#91, M) |
| `slice_mm` | 1 | #93 slice key (B) | T1 #22 slice pose (M): episode_draws['slice_mm'] | from the T2 draws (#20 episode draws, B): slice_mm = the plan's slice |
| `effort_by_stage` | 1 | outside, line 1510 | T1 #91 (B) | from the record's effort (#91, M) |
| `dart_stems` | 1 | #101 dart and residual json (C) | T1 #53 press plan and targets, the press (M) | the T2 dart stems come from the plan (dart_plan): #101 becomes B, reading the plan |
| `rec_out` | 1 | #102 phases json (C) | T1 #88 visual penetration (B) and #91 (B) | the record's output dict (#88 and #91 are B/M) |
| `cut_records` | 1 | outside, line 1564 | T1 #91 episode record (B) | from the RunState/cut log (#91, M) |
| `cut_occurred` | 1 | outside, line 1564 | T1 #91 (B) | from the cut log (#91, M) |
| `pieces_alive` | 1 | outside, line 1566 | T1 #91 (B) | from the scene's pieces (#91, M): a simulator read |
| `failure` | 1 | outside, line 1566 | T1 #91 (B) | from the outcome (#91, M): t2_runtime / tofu_outcome_t2 |
| `arm_collision` | 1 | outside, line 1567 | T1 #91 (B) | from the RunState's arm collision flags (#91, M) |
| `facts_t2` | 1 | #104 success from the outcome (M) | not in T1: the T2 outcome facts (the record's facts) | t2_runtime.assemble_facts(...) result: #104 (M) defines it from the RunState |
| `first_look` | 1 | #113 first look print (B) | T1 #113 first look print (B) and #112 press record (D) | the print reads RunState/record values: #113 becomes B reading the T2 record |
