# SPDX-License-Identifier: Apache-2.0
"""The start provenance of a T2 run: which simfoundry files the run loads, from which path and with which md5 (refused before the simulator boots).

Why: the simfoundry conda env imports the package from the old clone (/path/to/real2sim/SimFoundry) unless the run's own worktree comes first
on the path, and the old clone has no simfoundry/cutting. The solver files (the MPM, the press plate and the two-tool coupling) decide the physics,
so a run whose solver is not under its own worktree, or is not the pinned file, stops here, before OmniGibson boots. The run's notes keep the path
and the md5 of each file.

omnigibson is recorded, not refused: its file and the BEHAVIOR-1K HEAD of the deps repository it is in go to the notes after the import.
"""

import hashlib
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

#: The solver files of the T2 run, by path under the worktree, with the md5 each one must have (the files at the commit that carries them). A
#: change to one of them is a change of the physics: the pin is then updated on purpose, in the same commit.
SOLVER_PINS = {
    "simfoundry/cutting/mpm.py": "785f468c6c6699f71116ad1192a7924a",
    "simfoundry/cutting/press_plate.py": "ec45c46e2c83ddcd0443ac4e89fc8ee1",
    "simfoundry/cutting/two_tool_cosim.py": "768eecc7afaa60fd1bcbd2719db6d16e",
    "simfoundry/cutting/og_two_tool_cosim.py": "8a5c199c46a6b78b37d77fa9aaeebad3",
}


def _md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def provenance(worktree):
    """The simfoundry files the run will load: the package file and each solver file's path and md5, found without importing the solver.

    Why not an import: importing a solver module binds the pip 'warp' before Kit starts, and Kit's own warp is then shadowed (the slot 1 failure,
    4656d5e). So the record is the file the import system would load (find_spec's origin) and that file's md5. After Kit has started,
    confirm_after_kit imports each module and checks that the file it loaded is this one. Returns:
        {"worktree": the resolved worktree, "package": the simfoundry package's file, "solver": {path: {"module", "file", "md5"}}}.
    An entry that does not resolve has "error" in place of "file" and "md5" (check refuses it).
    """
    import simfoundry  # the package's own file: the worktree check of the runner also reads it
    solver = {}
    for rel in SOLVER_PINS:
        name = rel[: -len(".py")].replace("/", ".")
        try:
            spec = importlib.util.find_spec(name)  # the parent package is imported (no submodule of simfoundry.cutting is); the module is not
        except ImportError as exc:  # the package here has no such module (the old clone has no simfoundry/cutting): the check names it
            solver[rel] = {"module": name, "file": None, "md5": None, "error": f"{type(exc).__name__}: {exc}"}
            continue
        if spec is None or not spec.origin:
            solver[rel] = {"module": name, "file": None, "md5": None, "error": "find_spec found no source file for it"}
            continue
        path = Path(spec.origin).resolve()
        solver[rel] = {"module": name, "file": str(path), "md5": _md5(path)}
    return {"worktree": str(Path(worktree).resolve()), "package": str(Path(simfoundry.__file__).resolve()), "solver": solver}


def confirm_after_kit(prov):
    """After Kit has started: imports each solver module and checks that the file it loaded is the one the pre-Kit record names.

    Refuses (SystemExit "refused: …") with the module and both paths when they differ, and records the loaded file as "loaded" in each entry.
    The import happens here, after the simulator is up, so the warp it binds is Kit's own. Returns prov.
    """
    for rel in SOLVER_PINS:
        entry = prov["solver"][rel]
        if entry.get("error") or entry.get("file") is None:
            raise SystemExit(f"refused: {rel} has no pre-Kit record ({entry.get('error')})")
        importlib.import_module(entry["module"])
        loaded = Path(sys.modules[entry["module"]].__file__).resolve()
        if str(loaded) != entry["file"]:
            raise SystemExit(f"refused: {entry['module']} is loaded from {loaded} after Kit started; the pre-Kit check found {entry['file']}")
        entry["loaded"] = str(loaded)
    return prov


def check(prov, pins, worktree):
    """Refuses the run (SystemExit "refused: …") unless every pinned solver file is loaded from under the worktree with the pinned md5.

    The message names the file and both values: the path and the worktree when the file is outside, the md5 found and the md5 pinned when it differs.
    A pinned file missing from the record, and a package loaded from outside the worktree, are refused too.
    """
    root = Path(worktree).resolve()
    package = Path(prov["package"]).resolve()
    if not package.is_relative_to(root):
        raise SystemExit(f"refused: the simfoundry package is loaded from {package}, not under the worktree {root}")
    for rel, pin in pins.items():
        entry = prov.get("solver", {}).get(rel)
        if entry is None:
            raise SystemExit(f"refused: {rel} is not in the run's provenance record")
        if entry.get("error"):
            raise SystemExit(f"refused: {rel} does not import ({entry['error']})")
        path = Path(entry["file"]).resolve()
        if not path.is_relative_to(root):
            raise SystemExit(f"refused: {rel} is loaded from {path}, not under the worktree {root}")
        if entry["md5"] != pin:
            raise SystemExit(f"refused: {rel} has md5 {entry['md5']} at {path}, pinned {pin}")
    return None


def omnigibson_record(module):
    """omnigibson's file and the BEHAVIOR-1K HEAD of the repository that holds it: recorded, never refused (the deps are the pinned ones).

    The head is `git rev-parse HEAD` in the file's folder. When that fails, the head is None and the reason is given. Nothing here raises: the
    notes are written after the run, and a failure to read the head must not stop it.
    """
    if module is None:
        return {"file": None, "deps_head": None, "reason": "omnigibson is not imported"}
    if not getattr(module, "__file__", None):
        return {"file": None, "deps_head": None, "reason": "omnigibson has no __file__"}
    try:
        path = Path(module.__file__).resolve()
        out = subprocess.run(["git", "-C", str(path.parent), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=30, check=False)
        head = out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
        reason = None if head else (out.stderr.strip() or f"git rev-parse exited {out.returncode}")
        return {"file": str(path), "deps_head": head, "reason": reason}
    except Exception as exc:  # noqa: BLE001 - recorded as the reason, not raised
        return {"file": None, "deps_head": None, "reason": f"{type(exc).__name__}: {exc}"}


def write_provenance_record(guard_only, out_dir, run_dir, name, record):
    """Writes the run's provenance now, and again at the end (the same file, replaced). Returns True when it was written.

    Why early: a run that stops after the imports (a refusal at the knife, a crash in the robots' placement) used to leave no record of which
    solver files it loaded. A guard-only run writes ``provenance_<name>.json`` in the output folder ``out_dir`` (its record is the whole file);
    a full run writes ``run_dir/run_notes.json`` with the record under "provenance" (the run's notes replace the file at the end).

    Never raises: a write that fails is printed with its path and the reason, and the run goes on (the failure is then the only trace).
    """
    if guard_only:
        path = Path(out_dir) / f"provenance_{name}.json"
        body = record
    else:
        path = Path(run_dir) / "run_notes.json"
        body = {"provenance": record}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(body, indent=1, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        return True
    except OSError as err:
        print(f"{name} provenance not written to {path}: {type(err).__name__}: {err}", flush=True)
        return False


def run_record(prov, worktree, mount_path, mount_sha256, environ, omnigibson_module):
    """The provenance a run writes: the solver files (provenance), omnigibson (omnigibson_record), the process's LD_LIBRARY_PATH and PYTHONPATH as the
    process saw them, the md5 of gpu_run.sh in the run tree (the launch wrapper; a run tree is clean, so it is the wrapper that ran), and the wrist
    mount file's path and sha256 with the fact that its status field is not read."""
    gpu_run = Path(worktree) / "scripts" / "elrobot" / "gpu_run.sh"
    return {
        "simfoundry": prov,
        "omnigibson": omnigibson_record(omnigibson_module),
        "ld_library_path": environ.get("LD_LIBRARY_PATH"),
        "pythonpath": environ.get("PYTHONPATH"),
        "gpu_run_sh_md5": _md5(gpu_run) if gpu_run.is_file() else None,
        "wrist_mount": {"path": str(mount_path), "sha256": str(mount_sha256), "status_field": "not read by the loader (the status text is about the T1 plan)"},
    }
