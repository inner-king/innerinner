# SPDX-License-Identifier: Apache-2.0
"""policy_server.py's report when a client leaves: the number of actions it served, with LeRobot stood in for.

The state's length used to be kept in the same variable as the count, so a state policy's report said the state's length plus the
ticks since. The server runs as it is, in its own process, with stand-ins for LeRobot's modules; its policy answers zeros.
"""

import socket
import subprocess
import sys
import textwrap
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "scripts" / "cutting" / "policy"
sys.path.insert(0, str(POLICY))
from policy_wire import pack  # noqa: E402

STAND_IN = textwrap.dedent('''
    import sys, types
    import torch

    class Config:
        type, device, n_action_steps, chunk_size = "act", "cpu", 20, 40
        @classmethod
        def from_pretrained(cls, path):
            return cls()

    class Policy:
        def __init__(self):
            self.config = Config()
            self.config.input_features = {"observation.state": types.SimpleNamespace(shape=(7,))}
        @classmethod
        def from_pretrained(cls, path, config=None):
            return cls()
        def to(self, device):
            return self
        def eval(self):
            return self
        def reset(self):
            pass
        def select_action(self, obs):
            assert tuple(obs["observation.state"].shape) == (7,)
            return torch.zeros(7)

    def make(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m

    for name in ("lerobot", "lerobot.configs", "lerobot.policies"):
        make(name)
    make("lerobot.configs.policies", PreTrainedConfig=Config)
    make("lerobot.policies.factory", get_policy_class=lambda kind: Policy,
         make_pre_post_processors=lambda *a, **k: ((lambda x: x), (lambda x: x)))
    sys.path.insert(0, sys.argv[1])
    sys.argv = ["policy_server.py", "--ckpt", "stand-in", "--port", sys.argv[2], "--device", "cpu"]
    import policy_server
    policy_server.main()
''')


@pytest.mark.parametrize("actions", [3, 0, 12])
def test_the_report_counts_the_actions_served(tmp_path, actions):
    pytest.importorskip("torch")
    wrapper = tmp_path / "serve.py"
    wrapper.write_text(STAND_IN)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "server.log"
    with open(log, "w") as out:
        server = subprocess.Popen([sys.executable, "-u", str(wrapper), str(POLICY), str(port)], stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(600):
            if "ready" in log.read_text() or server.poll() is not None:
                break
            time.sleep(0.1)
        assert "ready" in log.read_text(), log.read_text()
        conn = Client(("127.0.0.1", port), authkey=b"tofu")
        conn.send({"cmd": "reset"})
        assert conn.recv() == "ok"
        state = pack(np.arange(9, dtype=np.float32))  # longer than the policy's 7: the server takes the last 7
        for _ in range(actions):
            conn.send({"cmd": "act", "state": state, "env_state": pack(np.zeros(7, np.float32))})
            assert conn.recv()[1] == (7,)
        conn.close()
        for _ in range(100):
            if "client gone" in log.read_text():
                break
            time.sleep(0.1)
        assert f"client gone after {actions} actions" in log.read_text(), log.read_text()
    finally:
        server.terminate()  # the server this test started
        server.wait(timeout=10)
