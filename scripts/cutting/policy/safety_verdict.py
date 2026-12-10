# SPDX-License-Identifier: Apache-2.0
"""The safety verdict of one episode, read from safety_posthoc.py's record (pure: standard library).

An ElRobot episode (ep json "robot": "elrobot") counts as a success or an accepted demonstration only with a record of its own
arrays that saw no contact. Without one it has no verdict ("판정 없음"), which is not a failure of the policy and not a pass. Other
robots' episodes have no such record and are read as before.
"""

import hashlib
import json
from pathlib import Path

SCHEMA = "elrobot_safety/v1"
NOT_APPLICABLE, NO_VERDICT, CONTACT, CLEAN = "not_applicable", "safety_no_verdict", "safety_contact", "clean"


def record_path(ep_json):
    """An episode's safety record, beside its JSON: safety_ep_<seed>.json. The name does not start with ep_, so no search for the
    episodes (ep_*.json), here or outside the repository, takes a record for an episode."""
    ep_json = Path(ep_json)
    return ep_json.with_name(f"safety_{ep_json.name}")


def verdict(ep_json, info):
    """(state, reason) for the episode whose JSON is ``ep_json`` with content ``info``.

    state: NOT_APPLICABLE (not the ElRobot's), NO_VERDICT (no record, or not of this episode's arrays), CONTACT or CLEAN.
    """
    if info.get("robot") != "elrobot":
        return NOT_APPLICABLE, ""
    ep_json = Path(ep_json)
    path = record_path(ep_json)
    if not path.is_file():
        return NO_VERDICT, f"no {path.name} (run safety_posthoc.py)"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc["schema"] != SCHEMA or not isinstance(doc["safety_contact"], bool):
            return NO_VERDICT, f"{path.name}: not a {SCHEMA} record"
        npz = ep_json.with_suffix(".npz")
        if not npz.is_file() or hashlib.sha256(npz.read_bytes()).hexdigest() != doc["npz_sha256"]:
            return NO_VERDICT, f"{path.name}: not of this episode's arrays"
        if doc["safety_contact"]:
            hit = ", ".join(f"{k} 0 mm at step {doc[k]['step']}" for k, v in doc["contact"].items() if v)
            return CONTACT, hit
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as err:
        return NO_VERDICT, f"{path.name}: unreadable ({err!r})"
    return CLEAN, ""


def counts_as_pass(state):
    """Whether an episode in this state may count as a success or be accepted."""
    return state in (NOT_APPLICABLE, CLEAN)
