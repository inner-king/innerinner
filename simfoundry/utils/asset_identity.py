# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Check which asset files a saved scene would really read, before any physics starts.

A saved scene names its dataset objects by ``dataset_name``, ``category`` and ``model``, and OmniGibson resolves
them under the data root it was given (``OMNIGIBSON_DATA_PATH`` or its default). Under the wrong root the run reads
a file with the same name and different content, and nothing fails: on 2026-11-15 a run read the cutting board from
the default data root (md5 02187def...) where the scene was built from another one (md5 7d4047a8...), so the physics
was that of a different board.

``check_scene_assets`` reads each object's file from the data root, the way the run will, and compares it with three
things: the ``expected_file_hash`` the scene records, the scene's own copy under ``s13_usd`` (md5, sha256 and the
fingerprint of the model's ``usd/`` folder, so that a texture next to an unchanged ``.usd`` is caught too), and
nothing else. Each object gets one status:

* OK: every comparison that was made agrees, and at least one was made.
* MISMATCH: a comparison differs. The record says which one and gives both values and both paths.
* MISSING: the file the run reads, or the scene's copy, is not there.
* UNCHECKED: nothing in the scene could be compared, with the reason. OmniGibson resolves a robot's own path by its
  own rules, so a robot is UNCHECKED unless the caller gives its path in ``extra_paths``. UNCHECKED is not a pass:
  ``AssetReport.ok`` is true with UNCHECKED objects, and ``assert_scene_assets(strict=True)`` refuses them.

Standard library only (``hashlib``, ``json``, ``os``): this runs in any environment, before Isaac Sim starts.
"""

import argparse
import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

OK = "OK"
MISMATCH = "MISMATCH"
MISSING = "MISSING"
UNCHECKED = "UNCHECKED"

#: Where a saved scene keeps its own copy of each dataset object's USD, relative to the scene folder.
SCENE_COPY_DIR = "s13_usd"
#: Where the scene's saved state lives, relative to the scene folder; ``usd_path`` is relative to this folder.
SCENE_JSON = Path("s14_og") / "reconstructed_og_scene.json"

#: Environment variables that decide where OmniGibson reads its assets from, recorded next to every check.
ENVIRONMENT_NAMES = ("PYTHONPATH", "LD_LIBRARY_PATH")

_CHUNK = 1 << 20


class AssetIdentityError(RuntimeError):
    """The scene's assets are not the ones it was built from (or cannot be shown to be)."""


@dataclass(frozen=True)
class Comparison:
    """One comparison of the file the run reads with a value it is held against.

    Attributes:
        name: "expected" (the scene's ``expected_file_hash``), "scene_copy.md5", "scene_copy.sha256" or
            "scene_copy.folder".
        result: "same", "differs", or "absent" (the scene records no expected hash).
        left, right: the value read from the run's file and the value it is compared with (hex digests).
        left_path, right_path: the files the two values come from ("" for the expected hash).
    """

    name: str
    result: str
    left: str = ""
    right: str = ""
    left_path: str = ""
    right_path: str = ""

    def to_record(self):
        return dict(name=self.name, result=self.result, left=self.left, right=self.right,
                    left_path=self.left_path, right_path=self.right_path)


@dataclass
class ObjectCheck:
    """The check of one object of the scene.

    Attributes:
        name: The object's name in ``objects_info.init_info``.
        class_name: Its ``class_name``.
        status: OK, MISMATCH, MISSING or UNCHECKED.
        reason: Why, for MISSING and UNCHECKED; the first differing comparison for MISMATCH.
        read_path: The file the run reads ("" when none is known).
        copy_path: The scene's own copy ("" when there is none).
        expected: The scene's ``expected_file_hash``, or None when it records none.
        read_md5, read_sha256: Digests of the file the run reads (None when it was not read).
        read_folder: The fingerprint of that file's ``usd/`` folder (None when not a dataset object).
        comparisons: The ``Comparison`` records made, in order.
    """

    name: str
    class_name: str
    status: str
    reason: str = ""
    read_path: str = ""
    copy_path: str = ""
    expected: str = None
    read_md5: str = None
    read_sha256: str = None
    read_folder: str = None
    comparisons: list = field(default_factory=list)

    def differing(self):
        return [c for c in self.comparisons if c.result == "differs"]

    def to_record(self):
        return dict(name=self.name, class_name=self.class_name, status=self.status, reason=self.reason,
                    read_path=self.read_path, copy_path=self.copy_path, expected=self.expected,
                    read_md5=self.read_md5, read_sha256=self.read_sha256, read_folder=self.read_folder,
                    comparisons=[c.to_record() for c in self.comparisons])


@dataclass
class AssetReport:
    """The checks of every object of one scene against one data root.

    Attributes:
        scene: The scene's JSON path.
        data_root: The data root the files were read from.
        objects: One ``ObjectCheck`` per object, in the order the scene lists them.
        environment: ``capture_input_environment()`` at the time of the check.
    """

    scene: str
    data_root: str
    objects: list
    environment: dict = field(default_factory=dict)

    @property
    def problems(self):
        """The objects that are MISMATCH or MISSING, in scene order."""
        return [o for o in self.objects if o.status in (MISMATCH, MISSING)]

    @property
    def unchecked(self):
        """The names of the objects that could not be compared, in scene order."""
        return [o.name for o in self.objects if o.status == UNCHECKED]

    @property
    def ok(self):
        """True when no object is MISMATCH or MISSING. UNCHECKED objects do not make it false."""
        return not self.problems

    @property
    def records(self):
        """The whole report as a JSON-ready dict."""
        return dict(scene=self.scene, data_root=self.data_root, ok=self.ok, unchecked=self.unchecked,
                    objects=[o.to_record() for o in self.objects], environment=self.environment)


# -- hashing ----------------------------------------------------------------------------


def file_digests(path):
    """The md5 and sha256 hex digests of a file, read once."""
    md5, sha = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(_CHUNK), b""):
            md5.update(block)
            sha.update(block)
    return md5.hexdigest(), sha.hexdigest()


def folder_fingerprint(folder):
    """A sha256 over the sorted relative paths and content digests of every file under ``folder``.

    One changed file, added file or removed file changes it, so a texture next to an unchanged ``.usd`` is seen. None
    when the folder is not there.
    """
    folder = Path(folder)
    if not folder.is_dir():
        return None
    listing = hashlib.sha256()
    files = sorted((p for p in folder.rglob("*") if p.is_file()), key=lambda p: p.relative_to(folder).as_posix())
    for p in files:
        _, sha = file_digests(p)
        listing.update(f"{p.relative_to(folder).as_posix()}\t{sha}\n".encode())
    return listing.hexdigest()


# -- locating ---------------------------------------------------------------------------


def dataset_usd_path(data_root, dataset_name, category, model):
    """The file the run reads for a dataset object: the data root's ``<dataset>/objects/<category>/<model>/usd/``."""
    return Path(data_root) / dataset_name / "objects" / category / model / "usd" / f"{model}.usd"


def scene_copy_path(scene_dir, category, model):
    """The scene's own copy of a dataset object's USD, under ``s13_usd``."""
    return Path(scene_dir) / SCENE_COPY_DIR / "objects" / category / model / "usd" / f"{model}.usd"


def _locate(scene):
    """(scene folder, JSON path) for a scene given as a folder or as its saved-state JSON."""
    p = Path(scene)
    if p.is_dir():
        return p, p / SCENE_JSON
    scene_dir = p.parent.parent if p.parent.name == SCENE_JSON.parent.name else p.parent
    return scene_dir, p


# -- comparing --------------------------------------------------------------------------


def _same(name, left, right, left_path, right_path):
    return Comparison(name, "same" if left == right else "differs", left, right, str(left_path), str(right_path))


def _check_file(name, class_name, read, expected, copy=None, folders=False):
    """The check of one object whose file the run reads from ``read``, against ``expected`` and ``copy``."""
    check = ObjectCheck(name=name, class_name=class_name, status=UNCHECKED, read_path=str(read),
                        copy_path="" if copy is None else str(copy), expected=expected)
    if not Path(read).is_file():
        check.status = MISSING
        check.reason = f"the file the run reads is not there: {read}"
        return check
    check.read_md5, check.read_sha256 = file_digests(read)
    if folders:
        check.read_folder = folder_fingerprint(Path(read).parent)
    if expected is None:
        check.comparisons.append(Comparison("expected", "absent", "", "", str(read), ""))
    else:
        check.comparisons.append(_same("expected", check.read_md5, expected, read, ""))
    copy_missing = False
    if copy is not None:
        if not Path(copy).is_file():
            copy_missing = True
        else:
            copy_md5, copy_sha = file_digests(copy)
            check.comparisons.append(_same("scene_copy.md5", check.read_md5, copy_md5, read, copy))
            check.comparisons.append(_same("scene_copy.sha256", check.read_sha256, copy_sha, read, copy))
            if folders:
                check.comparisons.append(_same("scene_copy.folder", check.read_folder,
                                               folder_fingerprint(Path(copy).parent),
                                               Path(read).parent, Path(copy).parent))
    compared = [c for c in check.comparisons if c.result in ("same", "differs")]
    if check.differing():
        first = check.differing()[0]
        check.status = MISMATCH
        check.reason = f"{first.name} differs"
    elif copy_missing:
        check.status = MISSING
        check.reason = f"the scene's own copy is not there: {copy}"
    elif compared:
        check.status = OK
    else:
        check.status = UNCHECKED
        check.reason = "the scene records no expected_file_hash and has no copy to compare with"
    return check


def _check_dataset(name, args, scene_dir, data_root):
    dataset, category, model = args.get("dataset_name"), args.get("category"), args.get("model")
    if not all(isinstance(v, str) and v for v in (dataset, category, model)):
        return ObjectCheck(name, "DatasetObject", UNCHECKED, reason="args lack dataset_name, category or model")
    read = dataset_usd_path(data_root, dataset, category, model)
    copy = scene_copy_path(scene_dir, category, model)
    return _check_file(name, "DatasetObject", read, args.get("expected_file_hash"), copy=copy, folders=True)


def _check_usd(name, args, json_dir):
    rel = args.get("usd_path")
    if not isinstance(rel, str) or not rel:
        return ObjectCheck(name, "USDObject", UNCHECKED, reason="args lack usd_path")
    return _check_file(name, "USDObject", Path(json_dir) / rel, args.get("expected_file_hash"))


def check_scene_assets(scene, data_root, extra_paths=None):
    """Checks every object of a scene against the files under ``data_root``.

    Args:
        scene: The scene folder, or its ``s14_og/reconstructed_og_scene.json``.
        data_root: The data root the run would read dataset objects from.
        extra_paths: {object name: file} for objects that OmniGibson resolves by its own rules (a robot). Only
            objects that are not DatasetObject or USDObject may be given here.

    Returns:
        An ``AssetReport``.

    Raises:
        FileNotFoundError: if the scene's JSON is not there.
        ValueError: if the JSON has no ``objects_info.init_info``, or ``extra_paths`` names an object that is not in
            the scene or one this module does not resolve by path.
    """
    scene_dir, json_path = _locate(scene)
    with open(json_path) as f:
        doc = json.load(f)
    try:
        init_info = doc["objects_info"]["init_info"]
    except (KeyError, TypeError) as e:
        raise ValueError(f"{json_path} has no objects_info.init_info") from e
    extra_paths = dict(extra_paths or {})
    unknown = sorted(set(extra_paths) - set(init_info))
    if unknown:
        raise ValueError(f"extra_paths names objects that are not in the scene: {unknown}")
    objects = []
    for name, entry in init_info.items():
        class_name = entry.get("class_name")
        args = entry.get("args") or {}
        if class_name in ("DatasetObject", "USDObject") and name in extra_paths:
            raise ValueError(f"{name} ({class_name}) is read from the data root or the scene, not from extra_paths")
        if class_name == "DatasetObject":
            objects.append(_check_dataset(name, args, scene_dir, data_root))
        elif class_name == "USDObject":
            objects.append(_check_usd(name, args, json_path.parent))
        elif name in extra_paths:
            objects.append(_check_file(name, class_name, extra_paths[name], args.get("expected_file_hash")))
        else:
            objects.append(ObjectCheck(name, class_name, UNCHECKED, expected=args.get("expected_file_hash"),
                                       reason="resolved inside OmniGibson; give its path in extra_paths to check it"))
    return AssetReport(scene=str(json_path), data_root=str(data_root), objects=objects,
                       environment=capture_input_environment())


def describe(check):
    """One line for an object's problem: which comparison, both values and both paths."""
    head = f"{check.name} ({check.class_name}): {check.status}"
    if check.status == MISMATCH:
        c = check.differing()[0]
        right = c.right_path or "the scene's expected_file_hash"
        return (f"{head}, {c.name}: read {c.left} from {c.left_path}, compared with {c.right} from {right}")
    return f"{head}, {check.reason}"


def assert_scene_assets(scene, data_root, extra_paths=None, strict=False):
    """``check_scene_assets``, raising if the scene's assets are not shown to be the ones it was built from.

    The message gives the first problem in scene order (its object, its comparison, both values and both paths), so
    that a run can stop before physics starts with the reason in its log.

    Raises:
        AssetIdentityError: if an object is MISMATCH or MISSING, or, with ``strict``, UNCHECKED.
    """
    report = check_scene_assets(scene, data_root, extra_paths=extra_paths)
    if report.problems:
        raise AssetIdentityError(f"asset identity check failed: {describe(report.problems[0])}")
    if strict and report.unchecked:
        first = next(o for o in report.objects if o.name == report.unchecked[0])
        raise AssetIdentityError(f"asset identity check is not complete (strict): {describe(first)}")
    return report


def capture_input_environment(environ=None):
    """The variables that decide which assets OmniGibson reads, and the working directory, as a JSON-ready dict."""
    env = os.environ if environ is None else environ
    names = sorted(k for k in env if k.startswith("OMNIGIBSON_")) + list(ENVIRONMENT_NAMES)
    return dict(variables={k: env.get(k) for k in names}, cwd=os.getcwd())


# -- command line -----------------------------------------------------------------------


def _extra(text):
    name, sep, path = text.partition("=")
    if not sep or not name or not path:
        raise argparse.ArgumentTypeError(f"expected NAME=PATH, got {text!r}")
    return name, path


def _render(report):
    lines = [f"scene:     {report.scene}", f"data root: {report.data_root}",
             f"result:    {'OK' if report.ok else 'NOT OK'}"]
    if report.problems:
        lines.append(f"FIRST PROBLEM: {describe(report.problems[0])}")
    for o in report.objects:
        lines.append(f"  [{o.status:<9}] {o.name} ({o.class_name})" + (f": {o.reason}" if o.status != OK else ""))
    if report.unchecked:
        lines.append(f"UNCHECKED: {', '.join(report.unchecked)}")
    return "\n".join(lines)


def main(argv=None):
    """Command line: exit 0 when the assets are shown to be right, 1 when one is wrong or missing (and, with
    --strict, when one cannot be checked), 2 on a usage error.
    """
    parser = argparse.ArgumentParser(prog="python -m simfoundry.utils.asset_identity",
                                     description="Check a saved scene's asset files against a data root.")
    parser.add_argument("--scene", required=True, help="the scene folder or its s14_og/reconstructed_og_scene.json")
    parser.add_argument("--data-root", required=True, help="the data root the run reads dataset objects from")
    parser.add_argument("--extra", action="append", default=[], type=_extra, metavar="NAME=PATH",
                        help="the file of an object OmniGibson resolves itself (a robot), e.g. robot0=/path/x.usd")
    parser.add_argument("--strict", action="store_true", help="exit 1 also when an object is UNCHECKED")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    args = parser.parse_args(argv)
    try:
        report = check_scene_assets(args.scene, args.data_root, extra_paths=dict(args.extra))
    except (OSError, ValueError) as e:
        print(f"asset_identity: {e}", file=sys.stderr)
        return 2
    print(json.dumps(report.records, indent=2) if args.json else _render(report))
    failed = not report.ok or (args.strict and bool(report.unchecked))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
