# SPDX-License-Identifier: Apache-2.0
"""``ast.literal_eval`` that also reads a path the publish scrub rewrote.

A string literal that began with a directory of the authors' machine now reads ``os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") +
"/rest"`` (and the same with other SIMFOUNDRY_* names, ``os.path.expanduser("~/...")``). The tests that read a constant out of a script's
syntax tree take its value from this function, which evaluates exactly those forms in the current environment: with the variable set
(as on the authors' machines) the value is the old absolute path; without it, the relative default.
"""
import ast
import os


def _eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _eval(node.left) + _eval(node.right)
    if isinstance(node, ast.Call):
        name = ast.unparse(node.func)
        if name == "os.environ.get" and len(node.args) == 2 and not node.keywords:
            return os.environ.get(_eval(node.args[0]), _eval(node.args[1]))
        if name == "os.path.expanduser" and len(node.args) == 1 and not node.keywords:
            return os.path.expanduser(_eval(node.args[0]))
    raise ValueError(f"not a literal and not a scrubbed path: {ast.unparse(node)[:80]}")


def literal_eval(node):
    try:
        return ast.literal_eval(node)
    except ValueError:
        return _eval(node)


def data_path(text):
    """A path a JSON fixture records as ``/path/to/simfoundry_logs/...`` (the publish scrub's spelling of the authors' run-data directory),
    as it reads on this machine: under SIMFOUNDRY_LOGS, or its relative default."""
    marker = "/path/to/simfoundry_logs"
    if text.startswith(marker):
        return os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + text[len(marker):]
    return text
