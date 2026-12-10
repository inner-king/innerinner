# SPDX-License-Identifier: Apache-2.0
"""The attributes and methods the T2 draft and its modules read on OmniGibson objects exist on those objects' classes (a gate, pure AST).

The draft and the T2 modules touch simulator objects: the environment, the scene, the robots, the knife, the board, the sensors, the
simulator (og.sim). A misspelt attribute on one of them fails only when the simulator runs, after about 90 s of loading; this gate reads
the classes instead, and needs no simulator and no GPU.

Reference: the OmniGibson source of the pinned checkout (deps/BEHAVIOR-1K, read only; the repository does not track it) and
simfoundry/robots/elrobot.py for ElRobot. A missing reference fails the gate; it is not skipped.

What the gate does:
  1. Index the classes: for each class, its own names (defs, properties, class-level assignments, nested classes, and self.x = ... in
     __init__), its base classes by name, and whether it defines __getattr__. A class's members are its own names plus its bases'
     members, recursively; a base name matches every class of that name.
  2. Type the names. SIM_NAMES is the reviewed table: which class a name means, and in which files (the same name is a dict or
     os.environ elsewhere). A name the table does not give is typed from its file's own bindings: a plain assignment, a for loop over a
     typed container, .values() or .items() of one, or a tuple of tuples, when the binding's type is unambiguous.
  3. Check every attribute read on a typed value. A name the class does not have is a FAILURE, with its line, the variable and its
     class. A name a class does not have, but whose class has a base outside the reference (Isaac Sim's SimulationContext), is EXTERNAL
     when EXTERNAL_ALLOW lists it, with the reason; an unlisted one still fails.
  4. The attribute reads on untyped values, and the untyped attributes of typed objects, are UNKNOWN: they are printed, and held exact by
     DOCUMENTED_UNKNOWN (a name that becomes typed, or stops being untyped, must be entered there again).
  5. The dynamic roots (DYNAMIC_ROOTS: lazy) are not checked, with the reason.

The T1 mark: a read the T1 copy (episode_tofu.py, verified on GPU) makes on the same name and the same class is marked "verified in T1".
The C blocks are T1's lines, so their reads are marked; the mark is information for review and does not pass a missing attribute.

Planted defects: a synthetic positive control (robot.base_link, as at t2_scene_apply.py:132, must fail) and a one-letter typo in a real
method name of the draft (a failure on its own line). The draft's base_link at t2_scene_apply.py:132 was fixed in 8af37fd (the robot's pose
is read from the robot object), so the draft test is an ordinary test that the draft has no failure.
"""

import ast, os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
TWOARM = REPO / "scripts" / "elrobot" / "twoarm"
ELROBOT_FILE = REPO / "simfoundry" / "robots" / "elrobot.py"
OG_CANDIDATES = [
    REPO / "deps" / "BEHAVIOR-1K" / "OmniGibson" / "omnigibson",
    Path((os.environ.get("SIMFOUNDRY_OLD_CLONE", "SimFoundry") + '/deps/BEHAVIOR-1K/OmniGibson/omnigibson')),
]
TARGETS = ["episode_t2.py", "t2_scene_apply.py", "t2_run_readings.py", "t2_episode_loop.py", "t2_physics_step.py", "t2_finish.py",
           "camera_guard_arms.py"]
T1_FILE = TWOARM / "episode_tofu.py"
ALL_FILES = set(TARGETS)
DRAFT_ONLY = {"episode_t2.py"}

#: What the names mean (reviewed): the class and the files where the name is that object. Elsewhere the same name is another value
#: (t2_finish's env is os.environ; t2_scene_apply's scene and t2_finish's knife and board are JSON dicts).
SIM_NAMES = {
    "env": ("Environment", DRAFT_ONLY),        # episode_t2.py: env = t2_scene_apply.make_env(...)
    "scene": ("Scene", DRAFT_ONLY),            # episode_t2.py: scene = env.scene
    "knife": ("USDObject", DRAFT_ONLY),        # episode_t2.py: knife = USDObject(name="knife", ...)
    "board": ("BaseObject", DRAFT_ONLY),       # episode_t2.py: board = t2_scene_apply.board_object(scene), a scene object
    "robot": ("ElRobot", ALL_FILES),           # the arm: robot parameters and the (right, left) loop of place_robots
    "right": ("ElRobot", ALL_FILES),           # episode_t2.py: right, left = robots["right_arm"], robots["left_arm"]
    "left": ("ElRobot", ALL_FILES),
}
#: Dotted paths that name a typed object (the simulator is the module global og.sim, set by simulator.py).
SIM_PATHS = {"og.sim": "Simulator"}
#: Names that hold a dict of typed objects: their values have the class (cams: episode_t2.py's external sensors; robots: its arms).
CONTAINERS = {
    "cams": "VisionSensor",
    "robots": "ElRobot",
}
#: Attributes whose values are dicts of typed objects (EntityPrim.links maps names to RigidPrim, .joints to JointPrim).
ELEMENT_ATTRS = {"links": "RigidPrim", "joints": "JointPrim"}
#: The module whose attributes are checked: og is the omnigibson package (its top-level names and its submodules).
MODULE_ROOTS = {"og": "omnigibson"}
#: Roots whose attributes resolve at run time: not checked, with the reason.
DYNAMIC_ROOTS = {
    "lazy": "lazy.py replaces its module with a LazyImporter (omnigibson/utils/lazy_import_utils.py): the names resolve when used",
}
#: Base names that come from the standard library (they add no attributes the gate would need), so they are not reported as outside.
STDLIB_BASES = {"ABC", "ABCMeta", "Generic", "Protocol", "Enum", "IntEnum"}
#: Attributes a class has through a base outside the reference, with the reason. Each entry is one name, not a pattern.
ISAAC_CONTEXT = ("the base Simulator inherits from, lazy.isaacsim.core.api.SimulationContext (Isaac Sim's code, not in the pinned "
                 "OmniGibson source, so the name is not checked against it)")
EXTERNAL_ALLOW = {
    ("Simulator", "stage"): ISAAC_CONTEXT,
    ("Simulator", "current_time"): ISAAC_CONTEXT,
    ("Simulator", "get_physics_dt"): ISAAC_CONTEXT,
}
#: The untyped reads the gate lists, held exact: a name (or the expression of an untyped attribute of a typed object) is here with
#: its reason. These are the draft's own values (data records, numpy and torch values, loop variables), not simulator objects the gate
#: can give a class to. The printed list is the source of this one.
DOCUMENTED_UNKNOWN = frozenset({
    'D',
    'I',
    'J',
    'OUT',
    'OWN_MOUNT_PARTS',
    'PARK_POS',
    'PL',
    'PR',
    'problems',
    'R',
    'R0',
    'raw_init',
    'aabbs',
    'args',
    'after',
    'arm_hits',
    'arm_links',
    'arms',
    'at',
    'background',
    'blade',
    'block',
    'board',
    'board_centre_k',
    'board_root_link',
    'c',
    'cams_cfg',
    'checks',
    'conv',
    'corners',
    'counts',
    'coupler',
    'coupling',
    'cur',
    'cut_rule',
    'dict',
    'diff',
    'drv',
    'e',
    'env',
    'environ',
    'errors',
    'fj_s',
    'frames_by_cam',
    'frel',
    'front_eye',
    'git',
    'guard_json',
    'guard_results',
    'hist',
    'hits',
    'hold0',
    'init',
    'inp',
    'j',
    'json_path',
    'knife.links',
    'knife.root_link',
    'knife_coupling',
    'knife_link',
    'knife_log',
    'knife_mesh',
    'left.get_joint_positions()',
    'left.get_joint_positions().float()',
    'left.get_joint_positions().float().cpu()',
    'left.joints',
    'left.links',
    'left_links',
    'link',
    'list',
    'loop',
    'names',
    'o',
    'obj',
    'obs',
    'other',
    'out',
    'own',
    'p',
    'parts',
    'ports',
    'poses',
    'press',
    'prim',
    'qL',
    'qR',
    'r',
    'record',
    'record_errors',
    'records',
    'reg',
    'results',
    'rig',
    'right.get_joint_positions()',
    'right.get_joint_positions().float()',
    'right.get_joint_positions().float().cpu()',
    'right.joints',
    'robot._articulation_view',
    'robot_',
    'row',
    'rows',
    'run_setup',
    's',
    'scene',
    'scene.transition_rule_api',
    'seen',
    'sim',
    'sink',
    'skipped',
    'solver',
    'stack',
    'stage',
    'steps_clipped_all',
    'steps_demand_all',
    'str',
    't',
    'tgt',
    'ticks_result',
    'timing',
    'type',
    'u',
    'v',
    'value',
    'values',
    'view',
    'visual_run',
    'xy',
})


def og_source():
    """The OmniGibson package of the pinned checkout. Missing means the gate fails: the reference is not optional."""
    for path in OG_CANDIDATES:
        if (path / "__init__.py").is_file():
            return path
    raise FileNotFoundError(f"no OmniGibson source for the reference (looked in {[str(p) for p in OG_CANDIDATES]})")


def _simple_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


class ClassInfo:
    def __init__(self, name, path, bases):
        self.name, self.path, self.bases = name, path, bases
        self.own = set()
        self.dynamic = False


def _class_info(node, path):
    info = ClassInfo(node.name, path, [b for b in (_simple_name(x) for x in node.bases) if b and b != "object"])
    for stmt in node.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info.own.add(stmt.name)
            if stmt.name == "__getattr__":
                info.dynamic = True
            if stmt.name == "__init__":
                for inner in ast.walk(stmt):
                    if isinstance(inner, ast.Attribute) and isinstance(inner.ctx, ast.Store) \
                            and isinstance(inner.value, ast.Name) and inner.value.id == "self":
                        info.own.add(inner.attr)
        elif isinstance(stmt, ast.ClassDef):
            info.own.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                info.own.update(n.id for n in ast.walk(target) if isinstance(n, ast.Name))
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            info.own.add(stmt.target.id)
    return info


class Hierarchy:
    """The classes of the OmniGibson source and ElRobot, by simple name, and the names of omnigibson's top level and submodules."""

    def __init__(self, og_dir, extra_files=(ELROBOT_FILE,)):
        self.by_name = {}
        for path in sorted(og_dir.rglob("*.py")) + [Path(p) for p in extra_files]:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    self.by_name.setdefault(node.name, []).append(_class_info(node, path))
        self.module_names = set()
        init = ast.parse((og_dir / "__init__.py").read_text(encoding="utf-8"))
        for stmt in init.body:
            if isinstance(stmt, (ast.FunctionDef, ast.ClassDef)):
                self.module_names.add(stmt.name)
            elif isinstance(stmt, ast.Assign):
                self.module_names.update(n.id for t in stmt.targets for n in ast.walk(t) if isinstance(n, ast.Name))
            elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
                self.module_names.update((a.asname or a.name).split(".")[0] for a in stmt.names)
        self.module_names.update(p.stem for p in og_dir.iterdir() if p.suffix == ".py")
        self.module_names.update(p.name for p in og_dir.iterdir() if p.is_dir() and not p.name.startswith("__"))
        self._members = {}

    def has_class(self, name):
        return name in self.by_name

    def members(self, name, _seen=None):
        """All names a class has: its own, and its bases' recursively (every class of a base's name)."""
        if name in self._members:
            return self._members[name]
        seen = _seen if _seen is not None else set()
        if name in seen:
            return set()
        seen.add(name)
        out = set()
        for info in self.by_name.get(name, []):
            out |= info.own
            for base in info.bases:
                out |= self.members(base, seen)
        if _seen is None:
            self._members[name] = out
        return out

    def unresolved_bases(self, name, _seen=None):
        """The base names in a class's chain that the reference does not define."""
        seen = _seen if _seen is not None else set()
        if name in seen:
            return set()
        seen.add(name)
        found = set()
        for info in self.by_name.get(name, []):
            for base in info.bases:
                if base not in self.by_name:
                    found.add(base)
                found |= self.unresolved_bases(base, seen)
        return found

    def dynamic_classes(self, name, _seen=None):
        seen = _seen if _seen is not None else set()
        if name in seen:
            return set()
        seen.add(name)
        found = set()
        for info in self.by_name.get(name, []):
            if info.dynamic:
                found.add(name)
            for base in info.bases:
                found |= self.dynamic_classes(base, seen)
        return found


def _dotted(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
        return ".".join(reversed(parts))
    return None


def _root(node):
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call)):
        node = node.value if not isinstance(node, ast.Call) else node.func
    return node if isinstance(node, ast.Name) else None


class FileTyping:
    """The types of the names one file reads: the reviewed table (for the files it names), then the file's own bindings (a name bound
    to two types is untyped)."""

    def __init__(self, tree, filename):
        self.tree = tree
        self.filename = filename
        self.local = {}
        self.imported = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                self.imported.update((a.asname or a.name).split(".")[0] for a in node.names)
        for _ in range(3):
            self._bind_pass()

    def name_type(self, name):
        if name in SIM_NAMES:
            cls, files = SIM_NAMES[name]
            return cls if self.filename in files else None
        return self.local.get(name)

    def type_of(self, expr):
        if isinstance(expr, ast.Name):
            return self.name_type(expr.id)
        if isinstance(expr, ast.Attribute):
            return SIM_PATHS.get(_dotted(expr))
        if isinstance(expr, ast.Subscript):
            return self.element_type(expr.value)
        return None

    def element_type(self, expr):
        """The class of the values of a container expression: a container name, or an element attribute of a typed object."""
        if isinstance(expr, ast.Name):
            return CONTAINERS.get(expr.id) if expr.id not in SIM_NAMES else None
        if isinstance(expr, ast.Attribute) and expr.attr in ELEMENT_ATTRS and self.type_of(expr.value) is not None:
            return ELEMENT_ATTRS[expr.attr]
        return None

    def _set(self, name, cls):
        if cls is None or name in SIM_NAMES:
            return
        if name in self.local and self.local[name] != cls:
            self.local[name] = None
        elif name not in self.local:
            self.local[name] = cls

    def _bind_pass(self):
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                self._set(node.targets[0].id, self.type_of(node.value))
            elif isinstance(node, (ast.For, ast.AsyncFor)):
                it = node.iter
                if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr in ("values", "items"):
                    elem = self.element_type(it.func.value)
                    if isinstance(node.target, ast.Name) and it.func.attr == "values":
                        self._set(node.target.id, elem)
                    elif isinstance(node.target, ast.Tuple) and it.func.attr == "items" and len(node.target.elts) == 2 \
                            and isinstance(node.target.elts[1], ast.Name):
                        self._set(node.target.elts[1].id, elem)
                elif isinstance(node.target, ast.Name):
                    self._set(node.target.id, self.element_type(it))
                elif isinstance(node.target, ast.Tuple) and isinstance(it, (ast.Tuple, ast.List)):
                    for pos, elt in enumerate(node.target.elts):
                        if not isinstance(elt, ast.Name):
                            continue
                        types = {self.type_of(row.elts[pos]) if isinstance(row, (ast.Tuple, ast.List)) and pos < len(row.elts) else None
                                 for row in it.elts}
                        if len(types) == 1:
                            self._set(elt.id, types.pop())


def _check_file(name, source, hier, t1_pairs):
    """(failures, external, unknown, verified) for one file; each entry carries its line and text."""
    tree = ast.parse(source, filename=name)
    typing = FileTyping(tree, name)
    failures, external, verified = [], [], []
    unknown = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute):
            continue
        base = node.value
        text = ast.unparse(node)[:80]
        if isinstance(base, ast.Name) and base.id in MODULE_ROOTS:
            if node.attr not in hier.module_names:
                failures.append((name, node.lineno, text, MODULE_ROOTS[base.id], node.attr, ""))
            continue
        cls = typing.type_of(base)
        if cls is not None:
            if not hier.has_class(cls):
                failures.append((name, node.lineno, text, cls, node.attr, "the class is not in the reference"))
            elif node.attr in hier.members(cls):
                root = _root(base)
                if root is not None and (root.id, cls, node.attr) in t1_pairs:
                    verified.append((name, node.lineno, text, cls, node.attr))
            elif (cls, node.attr) in EXTERNAL_ALLOW:
                external.append((name, node.lineno, text, cls, node.attr, EXTERNAL_ALLOW[(cls, node.attr)]))
            else:
                outside = sorted(hier.unresolved_bases(cls) - STDLIB_BASES)
                reason = ("the class has a base outside the reference: " + ", ".join(outside)) if outside else ""
                failures.append((name, node.lineno, text, cls, node.attr, reason))
            continue
        root = _root(base)
        if root is None or root.id in typing.imported or root.id in DYNAMIC_ROOTS or root.id in ("self", "cls"):
            continue
        key = ast.unparse(base)[:60] if root.id in SIM_NAMES or root.id in CONTAINERS else root.id
        unknown.setdefault(key, []).append((name, node.lineno))
    return failures, external, unknown, verified


def _t1_pairs(hier_unused=None):
    tree = ast.parse(T1_FILE.read_text(encoding="utf-8"), filename=str(T1_FILE))
    typing = FileTyping(tree, "episode_tofu.py")
    pairs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            cls = typing.type_of(node.value)
            root = _root(node.value)
            if cls is not None and root is not None:
                pairs.add((root.id, cls, node.attr))
    return pairs


def check_sim_attributes(source_by_file=None, og_dir=None):
    """The gate's result over the target files: a dict with failures, external, unknown and verified (lists with file, line, text,
    class and attribute), and dynamic (the dynamic roots and the classes that define __getattr__)."""
    hier = Hierarchy(og_dir or og_source())
    if source_by_file is None:
        source_by_file = {name: (TWOARM / name).read_text(encoding="utf-8") for name in TARGETS}
    t1_pairs = _t1_pairs()
    out = {"failures": [], "external": [], "unknown": {}, "verified": []}
    for name, source in source_by_file.items():
        failures, external, unknown, verified = _check_file(name, source, hier, t1_pairs)
        out["failures"] += failures
        out["external"] += external
        out["verified"] += verified
        for key, places in unknown.items():
            out["unknown"].setdefault(key, []).extend(places)
    out["failures"] = sorted(set(out["failures"]))
    out["external"] = sorted(set(out["external"]))
    out["verified"] = sorted(set(out["verified"]))
    out["dynamic"] = {"roots": dict(DYNAMIC_ROOTS),
                      "getattr_classes": sorted({c for c in hier.by_name if hier.dynamic_classes(c)})}
    return out


def test_the_reference_is_present_and_the_gate_does_not_skip_without_it():
    hier = Hierarchy(og_source())  # raises when the checkout is missing: the gate fails, it is not skipped
    for cls in ("ElRobot", "ManipulationRobot", "Environment", "Scene", "USDObject", "BaseObject", "VisionSensor", "RigidPrim",
                "JointPrim", "Simulator"):
        assert hier.has_class(cls), f"{cls} is not in the reference: the gate cannot check the names that use it"


def test_a_missing_reference_is_a_failure_not_a_skip():
    with pytest.raises(FileNotFoundError):
        Hierarchy(Path("/nonexistent/omnigibson"))


def test_a_base_link_on_a_robot_is_a_failure_positive_control():
    """robot.base_link at t2_scene_apply.py:132 (ElRobot has no such attribute: its base is the link name list): the gate must flag it."""
    source = "def place(right, left):\n    for side, robot in ((\"right\", right), (\"left\", left)):\n" \
             "        p, q = robot.base_link.get_position_orientation()\n"
    out = check_sim_attributes({"t2_scene_apply.py": source})
    assert any(f[1] == 3 and f[4] == "base_link" and f[3] == "ElRobot" for f in out["failures"]), out["failures"]


def test_the_draft_and_its_modules_read_only_attributes_the_reference_has():
    out = check_sim_attributes()
    assert not out["failures"], "\n".join(f"{f[0]}:{f[1]}: {f[2]} ({f[3]}): {f[4]!r} {f[5]}".rstrip() for f in out["failures"])


def test_a_one_letter_typo_in_a_real_method_name_of_the_draft_is_a_failure():
    """robot.links["tool_frame"] is a RigidPrim (EntityPrim.links), and get_position_orientation is one of its methods: a misspelling
    of that name on its own line must fail there, with the class."""
    source = (TWOARM / "episode_t2.py").read_text(encoding="utf-8")
    old = 'robot.links["tool_frame"].get_position_orientation()'
    assert source.count(old) == 1
    line_no = source[:source.index(old)].count("\n") + 1
    planted = source.replace(old, 'robot.links["tool_frame"].get_position_orientatio()', 1)
    out = check_sim_attributes({"episode_t2.py": planted})
    assert any(f[1] == line_no and f[3] == "RigidPrim" and f[4] == "get_position_orientatio" for f in out["failures"]), out["failures"]


def test_the_untyped_reads_are_exactly_the_documented_ones():
    """A read the gate cannot give a class to is listed with its name: a name that becomes typed, or stops being untyped, is entered again."""
    out = check_sim_attributes()
    assert set(out["unknown"]) == set(DOCUMENTED_UNKNOWN), {
        "new": sorted(set(out["unknown"]) - set(DOCUMENTED_UNKNOWN)), "gone": sorted(set(DOCUMENTED_UNKNOWN) - set(out["unknown"]))}
