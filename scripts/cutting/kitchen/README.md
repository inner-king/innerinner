# Kitchen re-render with an ElRobot arm (12-10)

Re-draws finished food-cutting runs (`og_veg_cut.py` → `frames.npz`, `mesh_export.py` → `mesh/`) on top of a teammate SimFoundry scene
(the LiDAR kitchen `lidar_kitchen_full_lidar_boardfit`) with a right ElRobot arm that follows the recorded knife path **kinematically**
(IK per frame, drawing only — the physics is not re-run and the arm does not touch anything).

| file | what |
|---|---|
| `arm_track.py` | per-frame IK of the ElRobot (teammate MuJoCo model in `third_party/arm_viewer_20261208/`, not in git) to the knife pose; picks the board yaw ψ the arm can reach |
| `rend_kitchen.sh` | one food: `og_mesh_render.py --bg_scene … --place … --cam_json … --arm …` → per-camera mp4 + montage + 2× |
| `render_food.sh` | per-food material args and titles (ten foods) |
| `kitchen_scene_args.sh` | scene args: board pose / hidden scene objects / teammate top camera (values from the teammate `setup.json`) |

New `og_mesh_render.py` options (no option → same output as before): `--bg_scene`, `--bg_root`, `--bg_skip`, `--place x,y,top_z,yaw`,
`--board_size`, `--cam_json`, `--cam_def`, `--arm`, `--pedestal_bottom`, `--bg_keep_units`.
Korean write-up and numbers: `docs/FOOD_CUTTING_PROGRESS_ko.md` section 16.
