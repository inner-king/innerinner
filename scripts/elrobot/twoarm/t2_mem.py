# SPDX-License-Identifier: Apache-2.0
"""Memory markers of a T2 run: the resident set size (VmRSS) printed at each marked point, for reading a kill's place in the log.

A marker is one line, ``t2-mem: <block name> rss_mb=<integer>``, printed with flush=True. It is a different prefix from the phase markers
(``t2-phase:``), which keep their own test. The value is read from /proc/self/status; when that cannot be read, the marker prints -1 and the
run goes on: a marker never stops a run, and it changes no value the run uses.
"""

import re
import sys

PROC_STATUS = "/proc/self/status"
_VMRSS = re.compile(r"^VmRSS:\s+(\d+)\s+kB\s*$", re.M)


def rss_mb(path=PROC_STATUS):
    """The resident set size of this process in whole MB (VmRSS, kB divided by 1024, rounded down), or -1 when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as fh:
            text = fh.read()
    except OSError:
        return -1
    match = _VMRSS.search(text)
    if match is None:
        return -1
    return int(match.group(1)) // 1024


def mark(name, path=PROC_STATUS, out=None):
    """Prints ``t2-mem: <name> rss_mb=<n>`` (flushed) and returns the value. Never raises."""
    value = rss_mb(path)
    line = f"t2-mem: {name} rss_mb={value}"
    print(line, file=out if out is not None else sys.stdout, flush=True)
    return value


def triangles(soups):
    """The number of triangles in a {path: (n, 3, 3) array} mapping, for a marker's name. -1 when the value is not one; never raises."""
    try:
        return int(sum(len(v) for v in soups.values()))
    except Exception:  # noqa: BLE001 - a marker's name must never stop a run
        return -1
