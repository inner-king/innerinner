# Machine-specific paths

Scripts and tests that used to name a directory on the authors' machine now read it from an
environment variable, and fall back to a path relative to the working directory (run from the
repository root) or to the home directory.

| Variable | Default | What lives there |
|---|---|---|
| `SIMFOUNDRY_LOGS` | `simfoundry_logs` | run outputs, scenes, placement records, checkpoints |
| `SIMFOUNDRY_CONDA_ENVS` | `~/miniforge3/envs` | conda environments (`simfoundry`, `lerobot`, ...) |
| `SIMFOUNDRY_MINIFORGE` | `~/miniforge3` | the conda install |
| `SIMFOUNDRY_OLD_CLONE` | `SimFoundry` | an older checkout some environments still import |
| `SIMFOUNDRY_TOOLS` | `tools` | third-party policy code (Isaac-GR00T, openpi) |
| `SIMFOUNDRY_COMPAT_LIBS` | `compat_libs` | extra shared libraries for Isaac Sim |
| `SIMFOUNDRY_GPU_LOCK` | `GPU_LOCK` | lock file shared by GPU jobs |
| `SIMFOUNDRY_LIDAR` | `lidar_recorder_s3` | LiDAR captures |
| `SIMFOUNDRY_REPO`, `SIMFOUNDRY_HOME` | `.` | other locations under the home directory |

Many tests read data from `SIMFOUNDRY_LOGS` that is not part of this repository and skip when it is
missing.

Paths written in Markdown, comments, docstrings and JSON fixtures show as `/path/to/...`; they
describe where a file was on the authors' machine and are not read by the code.
