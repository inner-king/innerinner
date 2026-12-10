# SPDX-License-Identifier: Apache-2.0
"""The wire format of policy_server.py and its clients, in numpy only (no torch, no LeRobot), so the tests can reach it.

Arrays travel as (dtype, shape, bytes). An act message carries one key per camera, named as the camera is (``"front"``,
``"wrist"``, ``"top"``, ...), and a ``"cameras"`` list only when the cameras it sends are not front and wrist. The server
takes the camera list from the message (``select_cameras``) and refuses, with an error reply, anything that is not the
checkpoint's camera set. Nothing is substituted: a top camera is never read as a front one.

An error reply is ``("error", text)``. A client checks for it before it unpacks an action (``error_text``).
"""

import numpy as np

DEFAULT_CAMERAS = ("front", "wrist")  # the cameras of every run before the top camera existed
IMAGE_PREFIX = "observation.images."
DERIVED_IMAGE_KEYS = ("wrist_past",)  # the dicing variant B history frame: taken from the wrist camera, not a camera of its own
ERROR = "error"


class CameraError(ValueError):
    """The cameras a message sends are not the cameras the checkpoint takes (or the message is malformed)."""


def pack(a):
    a = np.ascontiguousarray(a)
    return (a.dtype.str, a.shape, a.tobytes())


def unpack(t):
    return np.frombuffer(t[2], dtype=t[0]).reshape(t[1]).copy()


def checkpoint_cameras(input_features):
    """The camera names a checkpoint takes: its ``observation.images.<name>`` inputs, minus the derived ones, sorted."""
    names = (k[len(IMAGE_PREFIX):] for k in input_features if k.startswith(IMAGE_PREFIX))
    return sorted(n for n in names if n not in DERIVED_IMAGE_KEYS)


def select_cameras(msg, expected, variant="none"):
    """The camera names of one act message, checked against the checkpoint's.

    Args:
        msg: the act message (a dict as the client sent it).
        expected: the checkpoint's camera names (``checkpoint_cameras``).
        variant: the dicing variant of the server; B needs the wrist camera for its history frame.

    Returns:
        The names the message sends, in the order it names them; [] for a checkpoint that takes no camera (state only, and not
        dicing variant B), whose server ignores the images as it always did.

    Raises:
        CameraError: when the names repeat, when they are not the checkpoint's set, when a named camera has no key in
            the message, or when variant B has no wrist camera.
    """
    if not expected and variant != "B":  # a state-only checkpoint: the images are not its inputs, so the server ignores them
        return []
    cams = msg.get("cameras", list(DEFAULT_CAMERAS))
    if not isinstance(cams, (list, tuple)) or not all(isinstance(c, str) for c in cams):
        raise CameraError(f"cameras must be a list of camera names, got {cams!r}")
    if len(set(cams)) != len(cams):
        raise CameraError(f"cameras repeats a name: {list(cams)}")
    if sorted(cams) != sorted(expected):
        raise CameraError(f"the checkpoint takes the cameras {sorted(expected)}, the environment sends {sorted(cams)}: "
                          "a camera is not replaced by another")
    absent = [c for c in cams if c not in msg]
    if absent:
        raise CameraError(f"the message names the cameras {list(cams)} but has no image for {absent}")
    if variant == "B" and "wrist" not in cams:
        raise CameraError("dice variant B takes the wrist camera's history: the message must carry the wrist camera")
    return list(cams)


def error_reply(text):
    return (ERROR, str(text))


def error_text(reply):
    """The error text of a reply, or None when the reply is an action (or anything else)."""
    if isinstance(reply, tuple) and len(reply) == 2 and reply[0] == ERROR and isinstance(reply[1], str):
        return reply[1]
    return None
