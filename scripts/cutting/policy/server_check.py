# SPDX-License-Identifier: Apache-2.0
"""Sends a few fake observations to a running policy_server.py and prints the actions (wire and API check).

The cameras are the checkpoint's: give one --camera NAME=HEIGHTxWIDTH for each (default: front and wrist, 224x224). A camera
set other than front and wrist is sent with the "cameras" list, as the client does (policy_wire.py). An error reply from the
server is printed and ends the check with exit code 1.

Usage: server_check.py [port] [--camera top=224x304 --camera wrist=224x224]
"""
import argparse
import sys
import time
from multiprocessing.connection import Client

import numpy as np

from policy_wire import DEFAULT_CAMERAS, error_text, pack


def parse_camera(text):
    name, _, size = text.partition("=")
    h, _, w = size.partition("x")
    if not name or not h.isdigit() or not w.isdigit():
        raise argparse.ArgumentTypeError(f"--camera wants NAME=HEIGHTxWIDTH, got {text!r}")
    return name, (int(h), int(w))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("port", nargs="?", type=int, default=6000)
    ap.add_argument("--camera", type=parse_camera, action="append", default=None)
    args = ap.parse_args()
    cameras = dict(args.camera) if args.camera else {c: (224, 224) for c in DEFAULT_CAMERAS}
    c = Client(("127.0.0.1", args.port), authkey=b"tofu")
    c.send({"cmd": "reset"})
    print("reset:", c.recv())
    for i in range(3):
        t0 = time.perf_counter()
        msg = {"cmd": "act", "state": pack(np.zeros(16, np.float32)), "env_state": pack(np.zeros(7, np.float32))}
        for name, (h, w) in cameras.items():
            msg[name] = pack(np.zeros((h, w, 3), np.uint8))
        if sorted(cameras) != sorted(DEFAULT_CAMERAS):
            msg["cameras"] = list(cameras)
        c.send(msg)
        reply = c.recv()
        text = error_text(reply)
        if text is not None:
            print("error reply:", text)
            c.close()
            sys.exit(1)
        act = np.frombuffer(reply[2], dtype=reply[0]).reshape(reply[1])
        print(i, act.shape, np.round(act, 3), f"{1e3 * (time.perf_counter() - t0):.1f} ms")
    c.close()


if __name__ == "__main__":
    main()
