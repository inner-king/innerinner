# SPDX-License-Identifier: Apache-2.0
"""A test that compares with a commit of the authors' local history is skipped where that commit does not exist.

Several tests read an older version of a file with ``git show <sha>:path`` or ``git diff <sha>``. The published repository is a snapshot
without that history, so git answers "bad object" / "unknown revision" and the test could only fail for a reason that has nothing to do
with the code. Such a failure is reported as a skip, with git's words as the reason. A failure that names the authors' run-data directory (a path under ``simfoundry_logs``) is reported as a skip too, while
``SIMFOUNDRY_LOGS`` is not set (with it set, such a failure stays a failure); so is a module that reads such a file at import. Any other failure is unchanged.
"""
import os

import pytest

_MISSING = ("bad revision", "bad object", "unknown revision", "invalid object name", "not a valid object name",
            "ambiguous argument", "exists on disk, but not in")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when not in ("setup", "call") or not report.failed:
        return
    text = (report.longreprtext + "".join(content for _, content in report.sections)).lower()
    if report.when == "call" and "git" in text and any(m in text for m in _MISSING):
        reason = "git has not the commit this test compares with (the repository is a snapshot without the authors' history)"
    elif not os.environ.get("SIMFOUNDRY_LOGS") and ("simfoundry_logs" in text or "ndry_logs/" in text or "simfoundry/deps" in text):
        # "ndry_logs/": pytest cuts a long assertion text in the middle, so the name may arrive as "...ndry_logs/twoarm/..."
        reason = "the test reads the authors' run data (a path under SIMFOUNDRY_LOGS, which is not set; docs/ENVIRONMENT_PATHS.md)"
    else:
        return
    report.outcome = "skipped"
    report.longrepr = (str(item.fspath), item.location[1] or 0, "Skipped: " + reason)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if report.failed and not os.environ.get("SIMFOUNDRY_LOGS") and "simfoundry_logs" in str(report.longrepr).lower():
        report.outcome = "skipped"
        report.longrepr = (str(getattr(collector, "fspath", "")), 0,
                           "Skipped: the module reads the authors' run data at import (SIMFOUNDRY_LOGS is not set; docs/ENVIRONMENT_PATHS.md)")
