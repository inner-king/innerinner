# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Focused CPU tests for π0.5 LoRA preparation: policy_server --task & Blocker A guards, Colab scripts, and run_eval_r3.sh."""

import hashlib
import json
import os
import socket
import subprocess
import sys
import textwrap
import time
from multiprocessing.connection import Client
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
POLICY = REPO / "scripts" / "cutting" / "policy"
COLAB = POLICY / "colab"
RUN_EVAL_R4 = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/dice_runner/run_eval_r4.sh'))
REAL_DS = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/train_main/ds_main'))
REAL_E_JSON = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/onearm_dice_policy/train_main/e.json'))

sys.path.insert(0, str(POLICY))
from policy_wire import pack  # noqa: E402


def test_resolve_task_preserves_act_default_and_honors_explicit_override():
    import policy_server as PS

    assert PS.resolve_task("none") == PS.TASK
    assert PS.resolve_task("A") == PS.DICE_TASK
    assert PS.resolve_task("B") == PS.DICE_TASK
    assert PS.resolve_task("none", PS.DICE_TASK) == PS.DICE_TASK
    assert PS.resolve_task("A", "custom task") == "custom task"


def test_resolve_peft_base_source_offline_with_revision_and_refs_main(tmp_path):
    import policy_server as PS

    rev = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"
    cache = tmp_path / "hf_cache"
    repo_dir = cache / "models--lerobot--pi05_base"
    snap = repo_dir / "snapshots" / rev
    snap.mkdir(parents=True)

    # Missing model.safetensors with explicit revision -> refused offline
    with pytest.raises(RuntimeError, match="offline PEFT load cannot find cached base weights"):
        PS.resolve_peft_base_source("lerobot/pi05_base", rev, hf_cache=cache, offline=True)

    # Missing refs/main with revision=None -> refused offline
    with pytest.raises(RuntimeError, match="missing .*refs/main"):
        PS.resolve_peft_base_source("lerobot/pi05_base", None, hf_cache=cache, offline=True)

    # Present refs/main + model.safetensors with revision=None -> resolves directly to snapshot
    (repo_dir / "refs").mkdir(parents=True, exist_ok=True)
    (repo_dir / "refs" / "main").write_text(rev + "\n", encoding="utf-8")
    (snap / "model.safetensors").write_bytes(b"weights")
    src_ref, rev_ref = PS.resolve_peft_base_source("lerobot/pi05_base", None, hf_cache=cache, offline=True)
    assert src_ref == str(snap) and rev_ref is None

    # Present model.safetensors with explicit revision -> resolves directly to snapshot
    src, out_rev = PS.resolve_peft_base_source("lerobot/pi05_base", rev, hf_cache=cache, offline=True)
    assert src == str(snap) and out_rev is None

    # Explicit --base-model-path
    src2, out_rev2 = PS.resolve_peft_base_source("lerobot/pi05_base", rev, base_model_path=snap, offline=True)
    assert src2 == str(snap) and out_rev2 is None


def test_load_policy_checked_pi05_stdout_tee_success_and_refusals():
    import policy_server as PS

    def make_cls(msg):
        class FakePolicy:
            @classmethod
            def from_pretrained(cls, source, **kw):
                if msg is not None:
                    print(msg)
                return ("loaded", source, kw)
        return FakePolicy

    pi05_cfg = SimpleNamespace(type="pi05")
    act_cfg = SimpleNamespace(type="act")

    # Success: real print() emitting Loaded state dict
    res = PS.load_policy_checked(make_cls("✓ Loaded state dict from model.safetensors"), "src", pi05_cfg)
    assert res[0] == "loaded"

    # Refusal 1: Returning model without loading pretrained weights
    with pytest.raises(RuntimeError, match="Returning model without loading pretrained weights"):
        PS.load_policy_checked(make_cls("Returning model without loading pretrained weights"), "src", pi05_cfg)

    # Refusal 2: Could not load state dict
    with pytest.raises(RuntimeError, match="Could not load state dict"):
        PS.load_policy_checked(make_cls("Could not load state dict from hub"), "src", pi05_cfg)

    # Refusal 3: Silent load without Loaded state dict marker
    with pytest.raises(RuntimeError, match="Loaded state dict from model.safetensors"):
        PS.load_policy_checked(make_cls(None), "src", pi05_cfg)

    # ACT path unchanged (prints nothing -> still succeeds)
    assert PS.load_policy_checked(make_cls(None), "src", act_cfg)[0] == "loaded"


def test_policy_server_passes_explicit_task_to_policy(tmp_path):
    pytest.importorskip("torch")
    wrapper = tmp_path / "serve_task.py"
    wrapper.write_text(textwrap.dedent('''
        import sys, types
        import torch

        seen_tasks = []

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
                seen_tasks.append(obs["task"])
                print("SEEN_TASK:", repr(obs["task"]), flush=True)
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
        sys.argv = [
            "policy_server.py", "--ckpt", "stand-in", "--port", sys.argv[2], "--device", "cpu",
            "--task", "dice the tofu on the board into a grid of cubes",
        ]
        import policy_server
        policy_server.main()
    '''))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    log = tmp_path / "server.log"
    with open(log, "w") as out:
        server = subprocess.Popen([sys.executable, "-u", str(wrapper), str(POLICY), str(port)], stdout=out, stderr=subprocess.STDOUT)
    try:
        for _ in range(300):
            if "ready" in log.read_text() or server.poll() is not None:
                break
            time.sleep(0.1)
        assert "ready" in log.read_text(), log.read_text()
        conn = Client(("127.0.0.1", port), authkey=b"tofu")
        conn.send({"cmd": "reset"})
        assert conn.recv() == "ok"
        conn.send({"cmd": "act", "state": pack(np.zeros(7, np.float32)), "env_state": pack(np.zeros(0, np.float32))})
        assert conn.recv()[1] == (7,)
        conn.close()
        for _ in range(50):
            if "SEEN_TASK:" in log.read_text():
                break
            time.sleep(0.05)
        assert "SEEN_TASK: 'dice the tofu on the board into a grid of cubes'" in log.read_text()
    finally:
        server.terminate()
        server.wait(timeout=10)


def test_colab_cli_real_help_contract():
    """Read-only contract check against installed colab CLI --help (0 session calls; skipped if colab absent)."""
    import shutil

    colab = shutil.which("colab") or ((os.path.expanduser("~/.local/bin") + '/colab') if Path((os.path.expanduser("~/.local/bin") + '/colab')).is_file() else None)
    if not colab:
        pytest.skip("colab CLI not installed on this machine")

    def help_text(sub):
        p = subprocess.run([colab, sub, "--help"], capture_output=True, text=True, check=False)
        assert p.returncode == 0, p.stderr
        return p.stdout

    assert "-s" in help_text("new") and "--gpu" in help_text("new") and "--name" not in help_text("new")
    up_h = help_text("upload")
    assert "-s" in up_h and "{local_path} {remote_path}" in up_h
    dl_h = help_text("download")
    assert "-s" in dl_h and "{remote_path} {local_path}" in dl_h
    assert "-s" in help_text("stop")
    ssh_h = help_text("ssh")
    assert "-s" in ssh_h and "-- CMD" in ssh_h
    assert "List all active sessions" in help_text("sessions")
    assert "usage rate" in help_text("usage").lower()

    # Static check: launch_pi05_colab.sh must never invoke colab rm/run/exec or new --name
    src = (COLAB / "launch_pi05_colab.sh").read_text(encoding="utf-8")
    for forbidden in ("new --gpu L4 --name", "colab_call \"$COLAB_TIMEOUT_S\" rm ", "colab_call \"$COLAB_TIMEOUT_S\" run ", "colab_call \"$COLAB_TIMEOUT_S\" exec "):
        assert forbidden not in src, forbidden


def test_pi05_colab_scripts_syntax_guards_and_cost_cap_watchdog(tmp_path):
    train_sh = COLAB / "pi05_lora_elrobot.sh"
    launch_sh = COLAB / "launch_pi05_colab.sh"
    for p in (train_sh, launch_sh):
        assert subprocess.run(["bash", "-n", str(p)], check=False).returncode == 0
    for mode, tmo in (("smoke", "2700"), ("main", "32400")):
        r1 = subprocess.run(["bash", str(train_sh), "--mode", mode, "--dry-run"], capture_output=True, text=True, check=False)
        assert r1.returncode == 0 and f"mode={mode}" in r1.stdout and f"timeout_s={tmo}" in r1.stdout
        r2 = subprocess.run(
            ["bash", str(launch_sh), mode, f"pi05-elrobot-{mode}", "--run-tag", "r2", "--dry-run"],
            capture_output=True, text=True, check=False,
        )
        assert r2.returncode == 0 and f"mode={mode}" in r2.stdout and "stop -s" in r2.stdout and "new -s" in r2.stdout

    # (d) dry-run --run-tag r2 assertions: PYTHONPATH ONLY on ssh lines, steps 150, new timeout 900, r2 paths
    r_dry = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-smoke-r2", "--run-tag", "r2", "--dry-run"],
        capture_output=True, text=True, check=False,
    )
    assert r_dry.returncode == 0
    dry_lines = r_dry.stdout.splitlines()
    assert any("timeout 900 " in l and " new -s pi05-elrobot-smoke-r2 --gpu L4" in l for l in dry_lines)
    assert any("--steps 150 --decay-steps 150 --warmup-steps 15" in l for l in dry_lines)
    assert any("pi05_smoke_r2" in l for l in dry_lines)
    for l in dry_lines:
        if "PYTHONPATH=" in l and not l.strip().startswith("preflight:"):
            assert "ssh" in l, f"PYTHONPATH must only appear on ssh lines: {l}"
        for non_ssh in (" new -s ", " usage", " upload -s ", " stop -s ", " sessions"):
            if non_ssh in l and "ssh" not in l:
                assert "PYTHONPATH=" not in l, f"PYTHONPATH leaked onto non-ssh line: {l}"

    # Missing or invalid --run-tag -> refused (rc=1)
    no_tag = subprocess.run(["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--dry-run"], capture_output=True, text=True, check=False)
    assert no_tag.returncode == 1
    bad_tag = subprocess.run(["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "bad", "--dry-run"], capture_output=True, text=True, check=False)
    assert bad_tag.returncode == 1

    # Prefix guard: foreign runtime name refused (rc=1)
    bad_rt = subprocess.run(["bash", str(launch_sh), "smoke", "gpu-g4-other", "--run-tag", "r2", "--dry-run"], capture_output=True, text=True, check=False)
    assert bad_rt.returncode == 1 and "pi05-elrobot-" in bad_rt.stderr

    # --watch-test without stub PI05_COLAB_BIN -> refused (rc=2)
    env_no_stub = {k: v for k, v in os.environ.items() if k != "PI05_COLAB_BIN"}
    wt_refused = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--watch-test"],
        capture_output=True, text=True, env=env_no_stub, check=False,
    )
    assert wt_refused.returncode == 2

    # Tiny local dataset & tokenizer dirs (with a symlink outside the dir to verify tar -h)
    tiny_ds = tmp_path / "tiny_ds"
    tiny_ds.mkdir()
    (tiny_ds / "info.json").write_text("{}\n")
    blob = tmp_path / "external_blob.bin"
    blob.write_bytes(b"tokenizer-blob-bytes")
    tiny_tok = tmp_path / "tiny_tok"
    tiny_tok.mkdir()
    (tiny_tok / "tokenizer.json").symlink_to(blob)

    dec = tmp_path / "DECISIONS.md"
    dec.write_text(
        "## 2026-12-05 22:45 일반 메모 (검토 대기)\n"
        "## 2026-12-05 22:50 π0.5 스모크 GO 결정\n",
        encoding="utf-8",
    )

    def make_strict_stub(
        case_dir,
        *,
        fail_upload=False,
        poll_responses=("RUNRC=0",),
        stop_mode="clean",  # clean | name_remains | orphan_endpoint | empty_sessions_active1 | usage_fail
        corrupt_download_sha=False,
    ):
        """Strict colab 0.8.0 stub: real [NAME] endpoint sessions format, Active assignments usage, ssh streams."""
        case_dir.mkdir(parents=True, exist_ok=True)
        stub = case_dir / "fake_colab"
        log_file = case_dir / "colab_calls.log"
        active_file = case_dir / "active.flag"
        stopped_file = case_dir / "stopped.flag"
        poll_count_file = case_dir / "poll.count"
        poll_dir = case_dir / "polls"
        poll_dir.mkdir(exist_ok=True)
        for i, resp in enumerate(poll_responses):
            (poll_dir / f"{i}.txt").write_text(resp + "\n", encoding="utf-8")
        last_poll_idx = len(poll_responses) - 1

        remote_dir = case_dir / "remote_files"
        remote_dir.mkdir(exist_ok=True)
        (remote_dir / "dummy.txt").write_text("ok\n", encoding="utf-8")
        small_tar = remote_dir / "small_artifacts.tar"
        ckpt_tar = remote_dir / "checkpoints.tar"
        subprocess.run(["tar", "-cf", str(small_tar), "-C", str(remote_dir), "dummy.txt"], check=True)
        subprocess.run(["tar", "-cf", str(ckpt_tar), "-C", str(remote_dir), "dummy.txt"], check=True)
        small_sha = hashlib.sha256(small_tar.read_bytes()).hexdigest()
        ckpt_sha = ("0" * 64) if corrupt_download_sha else hashlib.sha256(ckpt_tar.read_bytes()).hexdigest()

        stub.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env bash
            set -u
            echo "$@" >> "{log_file}"
            cmd="${{1:-}}"
            shift || true
            case "$cmd" in
              usage)
                [ $# -eq 0 ] || {{ echo "usage takes no args" >&2; exit 64; }}
                if [ -f "{stopped_file}" ] && [ "{stop_mode}" = "usage_fail" ]; then
                  echo "auth error" >&2
                  exit 1
                fi
                if [ -f "{stopped_file}" ] && [ "{stop_mode}" = "empty_sessions_active1" ]; then
                  echo "Usage rate: 13.89/hr"
                  echo "Active assignments: 1"
                elif [ -f "{stopped_file}" ] && [ "{stop_mode}" = "clean_with_other_g4" ]; then
                  echo "Usage rate: 12.35/hr"
                  echo "Active assignments: 1"
                elif [ -f "{active_file}" ]; then
                  echo "Usage rate: 13.89/hr"
                  echo "Active assignments: 1"
                else
                  echo "Usage rate: 12.35/hr"
                  echo "Active assignments: 0"
                fi
                ;;
              sessions)
                [ $# -eq 0 ] || {{ echo "sessions takes no args" >&2; exit 64; }}
                if [ -f "{stopped_file}" ]; then
                  case "{stop_mode}" in
                    clean|usage_fail|empty_sessions_active1)
                      echo "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)"
                      echo "[colab] Run 'colab update' to update."
                      echo "[colab] To silence this check, set enable_update_check: false"
                      echo "[colab] No active sessions found on server."
                      ;;
                    clean_with_other_g4)
                      echo "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)"
                      echo "[colab] Run 'colab update' to update."
                      echo "[colab] To silence this check, set enable_update_check: false"
                      echo "[?] m-s-other-g4 | Hardware: G4 | Running"
                      ;;
                    name_remains) echo "[pi05-elrobot-s1] m-s-abc123 | Hardware: L4 | Running" ;;
                    orphan_endpoint) echo "[?] m-s-abc123 | Hardware: L4 | Running" ;;
                  esac
                elif [ -f "{active_file}" ]; then
                  echo "[colab] A new version of Colab CLI is available: 0.8.1 (current: 0.8.0)"
                  echo "[pi05-elrobot-s1] m-s-abc123 | Hardware: L4 | Running"
                fi
                ;;
              new)
                [ "${{1:-}}" = "-s" ] && [ -n "${{2:-}}" ] && [ "${{3:-}}" = "--gpu" ] && [ "${{4:-}}" = "L4" ] && [ $# -eq 4 ] || {{
                  echo "bad new signature: $*" >&2; exit 64;
                }}
                touch "{active_file}"
                ;;
              upload)
                [ "${{1:-}}" = "-s" ] && [ -n "${{2:-}}" ] && [ $# -eq 4 ] && [ -f "$3" ] || {{
                  echo "bad upload signature: $*" >&2; exit 64;
                }}
                if [[ "$3" == *.tar ]] || [[ "$4" == *.tar ]]; then
                  echo "refused: tarball uploaded via colab upload instead of ssh stream" >&2
                  exit 65
                fi
                exit {1 if fail_upload else 0}
                ;;
              ssh)
                [ "${{1:-}}" = "-s" ] && [ -n "${{2:-}}" ] && [ "${{3:-}}" = "--" ] || {{
                  echo "bad ssh signature: $*" >&2; exit 64;
                }}
                shift 3
                if [[ "$*" == *"cat > "* ]]; then
                  cat > /dev/null
                  exit {1 if fail_upload else 0}
                elif [[ "$*" == *"sha256sum '/content/small_artifacts.tar'"* ]]; then
                  echo "Welcome Ubuntu 22.04.5 LTS"
                  echo "SHA256={small_sha}"
                elif [[ "$*" == *"sha256sum '/content/checkpoints.tar'"* ]]; then
                  echo "Welcome Ubuntu 22.04.5 LTS"
                  echo "SHA256={ckpt_sha}"
                elif [ "${{1:-}}" = "cat" ] && [ "${{2:-}}" = "/content/small_artifacts.tar" ]; then
                  cat "{small_tar}"
                elif [ "${{1:-}}" = "cat" ] && [ "${{2:-}}" = "/content/checkpoints.tar" ]; then
                  cat "{ckpt_tar}"
                elif [[ "$*" == *"RUNRC="* ]]; then
                  idx=0
                  [ -f "{poll_count_file}" ] && idx=$(cat "{poll_count_file}")
                  echo $((idx + 1)) > "{poll_count_file}"
                  [ "$idx" -gt {last_poll_idx} ] && idx={last_poll_idx}
                  cat "{poll_dir}/$idx.txt"
                fi
                ;;
              stop)
                [ "${{1:-}}" = "-s" ] && [ -n "${{2:-}}" ] && [ $# -eq 2 ] || {{
                  echo "bad stop signature: $*" >&2; exit 64;
                }}
                touch "{stopped_file}"
                if [ "{stop_mode}" = "clean" ]; then
                  rm -f "{active_file}"
                fi
                ;;
              *)
                echo "forbidden/unknown subcommand: $cmd $*" >&2
                exit 64
                ;;
            esac
        """))
        stub.chmod(0o755)
        return stub, log_file

    base_env = dict(
        os.environ,
        PI05_DECISIONS_FILE=str(dec),
        PI05_PY=sys.executable,
        PI05_LOCAL_DS=str(tiny_ds),
        PI05_LOCAL_TOK=str(tiny_tok),
        WATCH_POLL_S="0",
    )

    # Case 1: partial timestamp ("2026-12-05 22:5") -> refused (rc=2), 0 colab calls
    stub1, log1 = make_strict_stub(tmp_path / "c_partial")
    r_part = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:5"],
        capture_output=True, text=True, env=dict(base_env, PI05_COLAB_BIN=str(stub1), PI05_LOCAL_PULL=str(tmp_path / "pull1")), check=False,
    )
    assert r_part.returncode == 2 and not log1.exists()

    # Case 2: heading without "GO" ("2026-12-05 22:45") -> refused (rc=2), 0 colab calls
    stub2, log2 = make_strict_stub(tmp_path / "c_nogo")
    r_nogo = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:45"],
        capture_output=True, text=True, env=dict(base_env, PI05_COLAB_BIN=str(stub2), PI05_LOCAL_PULL=str(tmp_path / "pull2")), check=False,
    )
    assert r_nogo.returncode == 2 and not log2.exists()

    # Case 3: upload failure -> endpoint recorded, trap stops ONLY pi05-elrobot-s1 + verifies sessions/usage
    stub3, log3 = make_strict_stub(tmp_path / "c_upfail", fail_upload=True)
    pull3 = tmp_path / "pull3"
    r_up = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(stub3), PI05_LOCAL_PULL=str(pull3)), check=False,
    )
    assert r_up.returncode != 0
    assert (pull3 / "runtime_endpoint.txt").read_text().strip() == "m-s-abc123"
    calls3 = log3.read_text().splitlines()
    assert "stop -s pi05-elrobot-s1" in calls3 and "sessions" in calls3
    assert not any("gpu-g4" in c for c in calls3)

    # Case 4: remote run failure (rc=1 and rc=124) with noisy banner digits -> exact rc, NO checkpoints.tar, 0 tar uploads
    for fail_rc in (1, 124):
        stub4, log4 = make_strict_stub(
            tmp_path / f"c_runfail_{fail_rc}",
            poll_responses=("Welcome Ubuntu 22.04.5 LTS\nKernel 6.8.0-45\nALIVE", f"Banner 9999\nRUNRC={fail_rc}"),
        )
        pull4 = tmp_path / f"pull4_{fail_rc}"
        r_run = subprocess.run(
            ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
            capture_output=True, text=True,
            env=dict(base_env, PI05_COLAB_BIN=str(stub4), PI05_LOCAL_PULL=str(pull4)), check=False,
        )
        assert r_run.returncode == fail_rc
        calls4 = log4.read_text().splitlines()
        assert "stop -s pi05-elrobot-s1" in calls4
        assert not any("checkpoints.tar" in c for c in calls4)
        assert not any(c.startswith("upload ") and ".tar" in c for c in calls4)
        assert not any("gpu-g4" in c for c in calls4)

    # Case 5: cost-cap watchdog stops ONLY pi05-elrobot-s1 at cap - 0.1 CU (1.4 CU)
    stub5, log5 = make_strict_stub(tmp_path / "c_wdog")
    wd = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--watch-test"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(stub5), WATCH_STEP_S="600", PI05_LOCAL_PULL=str(tmp_path / "pull5")),
        check=False,
    )
    assert wd.returncode == 124, wd.stdout + wd.stderr
    assert "our_rate=2.7300" in wd.stdout
    calls5 = log5.read_text().splitlines()
    assert "stop -s pi05-elrobot-s1" in calls5 and "sessions" in calls5
    assert not any("gpu-g4" in c for c in calls5)

    # Case 6-9: all 4 stop-unconfirmed modes -> 3 stop retries, writes RUNTIME_LEAK_ALERT, exits non-zero
    for mode_name in ("name_remains", "orphan_endpoint", "empty_sessions_active1", "usage_fail"):
        stub_m, log_m = make_strict_stub(tmp_path / f"c_{mode_name}", poll_responses=("RUNRC=0",), stop_mode=mode_name)
        pull_m = tmp_path / f"pull_{mode_name}"
        r_m = subprocess.run(
            ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
            capture_output=True, text=True,
            env=dict(base_env, PI05_COLAB_BIN=str(stub_m), PI05_LOCAL_PULL=str(pull_m)), check=False,
        )
        assert r_m.returncode != 0, mode_name
        assert (pull_m / "RUNTIME_LEAK_ALERT").is_file(), mode_name
        assert log_m.read_text().splitlines().count("stop -s pi05-elrobot-s1") == 3, mode_name

    # Case 10: DEAD x 2 consecutive polls -> fast exit (rc=98)
    stub10, log10 = make_strict_stub(tmp_path / "c_dead", poll_responses=("Welcome 22.04\nDEAD", "DEAD"))
    pull10 = tmp_path / "pull10"
    r_dead = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(stub10), PI05_LOCAL_PULL=str(pull10)), check=False,
    )
    assert r_dead.returncode == 98 and "stop -s pi05-elrobot-s1" in log10.read_text().splitlines()

    # Case 11: download sha256 mismatch -> refuses to unpack and exits non-zero (rc=97)
    stub11, log11 = make_strict_stub(tmp_path / "c_badsha", poll_responses=("RUNRC=0",), corrupt_download_sha=True)
    pull11 = tmp_path / "pull11"
    r_sha = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(stub11), PI05_LOCAL_PULL=str(pull11)), check=False,
    )
    assert r_sha.returncode == 97
    assert not (pull11 / "checkpoints.tar").exists()
    assert not (pull11 / "dummy.txt").exists()
    assert "stop -s pi05-elrobot-s1" in log11.read_text().splitlines()

    # Case 12: update notice 3 lines + foreign [?] G4 session + Active assignments: 1 -> stop verified (rc=0, no LEAK_ALERT)
    stub12, log12 = make_strict_stub(tmp_path / "c_other_g4", poll_responses=("RUNRC=0",), stop_mode="clean_with_other_g4")
    pull12 = tmp_path / "pull12"
    r_g4 = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(stub12), PI05_LOCAL_PULL=str(pull12)), check=False,
    )
    assert r_g4.returncode == 0, r_g4.stdout + r_g4.stderr
    assert not (pull12 / "RUNTIME_LEAK_ALERT").exists()
    assert log12.read_text().splitlines().count("stop -s pi05-elrobot-s1") == 1

    # Case 13: [colab] No active sessions found on server. + Active assignments: 0 -> stop verified (rc=0, no LEAK_ALERT)
    stub13, log13 = make_strict_stub(tmp_path / "c_no_sess", poll_responses=("RUNRC=0",), stop_mode="clean")
    pull13 = tmp_path / "pull13"
    r_ns = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(stub13), PI05_LOCAL_PULL=str(pull13)), check=False,
    )
    assert r_ns.returncode == 0, r_ns.stdout + r_ns.stderr
    assert not (pull13 / "RUNTIME_LEAK_ALERT").exists()
    assert log13.read_text().splitlines().count("stop -s pi05-elrobot-s1") == 1

    # Case 14 (b): preflight shim check refusal (empty SHIM_DIR -> rc=2, 0 colab new calls)
    empty_shim = tmp_path / "empty_shim"
    empty_shim.mkdir()
    stub14, log14 = make_strict_stub(tmp_path / "c_preflight")
    r_pf = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(stub14), PI05_SHIM_DIR=str(empty_shim), PI05_LOCAL_PULL=str(tmp_path / "pull14")),
        check=False,
    )
    assert r_pf.returncode == 2 and not log14.exists()

    # Case 15 (c): new fails with orphan endpoint appearing in sessions -> RUNTIME_ORPHAN_SUSPECT, rc=94, 0 stop calls
    orphan_dir = tmp_path / "c_orphan"
    orphan_dir.mkdir()
    orphan_log = orphan_dir / "colab_calls.log"
    orphan_flag = orphan_dir / "orphan.flag"
    orphan_stub = orphan_dir / "fake_colab"
    orphan_stub.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$@" >> "{orphan_log}"
        case "$1" in
          sessions)
            echo "[?] m-s-existing-g4 | Hardware: G4 | Running"
            [ -f "{orphan_flag}" ] && echo "[?] m-s-orphan99 | Hardware: L4 | Running"
            exit 0
            ;;
          usage)
            echo "Usage rate: 12.35/hr"
            echo "Active assignments: 1"
            ;;
          new)
            touch "{orphan_flag}"
            exit 1
            ;;
          stop)
            exit 0
            ;;
        esac
    """))
    orphan_stub.chmod(0o755)
    pull15 = tmp_path / "pull15"
    r_orp = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(orphan_stub), PI05_LOCAL_PULL=str(pull15)), check=False,
    )
    assert r_orp.returncode == 94, r_orp.stdout + r_orp.stderr
    assert "RUNTIME_ORPHAN_SUSPECT m-s-orphan99" in r_orp.stderr
    assert not any(c.startswith("stop ") for c in orphan_log.read_text().splitlines())

    # Case 16: new fails rc=1 BUT sessions has literal [pi05-elrobot-s1] -> stop -s called once, rc=1, no orphan alert
    named_dir = tmp_path / "c_named_fail"
    named_dir.mkdir()
    named_log = named_dir / "colab_calls.log"
    named_active = named_dir / "active.flag"
    named_stub = named_dir / "fake_colab"
    named_stub.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$@" >> "{named_log}"
        case "$1" in
          sessions)
            echo "[?] m-s-existing-g4 | Hardware: G4 | Running"
            [ -f "{named_active}" ] && echo "[pi05-elrobot-s1] m-s-named1 | Hardware: L4 | Running"
            exit 0
            ;;
          usage)
            if [ -f "{named_active}" ]; then
              echo "Usage rate: 15.08/hr"
              echo "Active assignments: 2"
            else
              echo "Usage rate: 12.35/hr"
              echo "Active assignments: 1"
            fi
            ;;
          new)
            touch "{named_active}"
            exit 1
            ;;
          stop)
            [ "$2" = "-s" ] && [ "$3" = "pi05-elrobot-s1" ] && rm -f "{named_active}"
            exit 0
            ;;
          ssh)
            exit 1
            ;;
        esac
    """))
    named_stub.chmod(0o755)
    pull16 = tmp_path / "pull16"
    r_nm = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-05 22:50"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(named_stub), PI05_LOCAL_PULL=str(pull16)), check=False,
    )
    assert r_nm.returncode == 1, r_nm.stdout + r_nm.stderr
    assert not (pull16 / "RUNTIME_ORPHAN_SUSPECT").exists()
    assert named_log.read_text().splitlines().count("stop -s pi05-elrobot-s1") == 1

    # Case 17: zero usage delta (before 2.73 -> after 2.73) falls back to 2.73 CU/h and stops at 1.4 CU (~1846s < 3480s wall)
    fb_dir = tmp_path / "c_fallback_273"
    fb_dir.mkdir()
    fb_log = fb_dir / "colab_calls.log"
    fb_act = fb_dir / "active.flag"
    fb_stub = fb_dir / "fake_colab"
    fb_stub.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$@" >> "{fb_log}"
        case "$1" in
          usage)
            echo "Usage rate: 2.73/hr"
            if [ -f "{fb_act}" ]; then
              echo "Active assignments: 1"
            else
              echo "Active assignments: 0"
            fi
            ;;
          sessions)
            [ -f "{fb_act}" ] && echo "[pi05-elrobot-s1] m-s-fb1 | Hardware: L4 | Running"
            exit 0
            ;;
          new)
            touch "{fb_act}"
            exit 0
            ;;
          stop)
            rm -f "{fb_act}"
            exit 0
            ;;
        esac
    """))
    fb_stub.chmod(0o755)
    wd_fb = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--watch-test"],
        capture_output=True, text=True,
        env=dict(base_env, PI05_COLAB_BIN=str(fb_stub), WATCH_STEP_S="100", PI05_LOCAL_PULL=str(tmp_path / "pull17")),
        check=False,
    )
    assert wd_fb.returncode == 124, wd_fb.stdout + wd_fb.stderr
    assert "our_rate=2.7300" in wd_fb.stdout
    assert "STOP_CU" in wd_fb.stderr and "STOP_WALL" not in wd_fb.stderr

    # Case 18: our_rate floor at 2.73 CU/h (0.77 -> 2.73, 5.27 -> 5.27, negative -2.73 -> 2.73)
    for tag, r_bef, r_aft, exp_rate in (
        ("small_pos", "2.73", "3.50", "2.7300"),
        ("large_pos", "2.73", "8.00", "5.2700"),
        ("negative", "12.35", "9.62", "2.7300"),
    ):
        d = tmp_path / f"c_floor_{tag}"
        d.mkdir()
        act = d / "active.flag"
        st = d / "fake_colab"
        st.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env bash
            case "$1" in
              usage)
                if [ -f "{act}" ]; then
                  echo "Usage rate: {r_aft}/hr"
                  echo "Active assignments: 1"
                else
                  echo "Usage rate: {r_bef}/hr"
                  echo "Active assignments: 0"
                fi
                ;;
              sessions)
                [ -f "{act}" ] && echo "[pi05-elrobot-s1] m-s-{tag} | Hardware: L4 | Running"
                exit 0
                ;;
              new) touch "{act}"; exit 0 ;;
              stop) rm -f "{act}"; exit 0 ;;
            esac
        """))
        st.chmod(0o755)
        r_fl = subprocess.run(
            ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--watch-test"],
            capture_output=True, text=True,
            env=dict(base_env, PI05_COLAB_BIN=str(st), WATCH_STEP_S="200", PI05_LOCAL_PULL=str(tmp_path / f"pull_fl_{tag}")),
            check=False,
        )
        assert r_fl.returncode == 124, (tag, r_fl.stdout, r_fl.stderr)
        assert f"our_rate={exp_rate}" in r_fl.stdout, (tag, r_fl.stdout)


def test_colab_ssh_noorigin_shim_loopback_via_sh_child():
    """(a) Real colab_cli.commands.ssh._connect_websocket against a loopback server via /bin/sh -c child."""
    import threading

    colab_bin = Path((os.path.expanduser("~/.local/bin") + '/colab'))
    if not colab_bin.is_file():
        pytest.skip("colab CLI not installed on this machine")
    resolved = colab_bin.resolve()
    shebang = resolved.read_text(encoding="utf-8").splitlines()[0].lstrip("#!").strip()
    colab_py = shebang.split()[0]
    if not Path(colab_py).is_file():
        pytest.skip(f"colab python not found: {colab_py}")

    shim_dir = COLAB / "colab_ssh_noorigin"

    def probe_origin(with_shim: bool) -> bool:
        received = {}
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        def accept_once():
            conn, _ = srv.accept()
            data = conn.recv(4096).decode("utf-8", errors="replace")
            received["raw"] = data
            conn.sendall(b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\n\r\n")
            conn.close()
            srv.close()

        t = threading.Thread(target=accept_once, daemon=True)
        t.start()
        env = dict(os.environ)
        if with_shim:
            env["PYTHONPATH"] = str(shim_dir)
        else:
            env.pop("PYTHONPATH", None)
        py_code = f"from colab_cli.commands.ssh import _connect_websocket\ntry:\n  _connect_websocket('ws://127.0.0.1:{port}/colab/ssh', 'ssh-ed25519 AAAA')\nexcept BaseException:\n  pass\n"
        subprocess.run(["/bin/sh", "-c", 'exec "$1" -c "$2"', "_", colab_py, py_code], env=env, capture_output=True, check=False)
        t.join(timeout=5)
        assert "raw" in received, "loopback server did not receive HTTP upgrade"
        headers_lower = [ln.split(":", 1)[0].strip().lower() for ln in received["raw"].splitlines()[1:] if ":" in ln]
        return "origin" in headers_lower

    assert probe_origin(with_shim=False) is True, "expected Origin header WITHOUT shim"
    assert probe_origin(with_shim=True) is False, "expected NO Origin header WITH shim in /bin/sh child"


def _extract_launch_and_poll_cmds(launch_sh: Path):
    """Extract actual LAUNCH_CMD and POLL_CMD strings from launch_pi05_colab.sh --dry-run (no copied literals)."""
    out = subprocess.check_output(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s1", "--run-tag", "r2", "--dry-run"],
        text=True,
    )
    launch_cmd = poll_cmd = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("LAUNCH_CMD:"):
            launch_cmd = s.split('bash -lc "', 1)[1][:-1]
        elif s.startswith("POLL_CMD:"):
            poll_cmd = s.split('bash -lc "', 1)[1].rsplit('" (RUNRC/', 1)[0]
    assert launch_cmd and poll_cmd, out
    return launch_cmd, poll_cmd


@pytest.mark.parametrize("exit_code", [0, 3])
def test_launch_and_poll_cmd_real_local_bash_lifecycle(tmp_path, exit_code):
    """Execute the real LAUNCH_CMD and POLL_CMD locally via bash -lc: must report ALIVE then RUNRC=<exit_code>."""
    launch_cmd, poll_cmd = _extract_launch_and_poll_cmds(COLAB / "launch_pi05_colab.sh")
    fake_content = tmp_path / f"content_{exit_code}"
    fake_content.mkdir()
    (fake_content / "pi05_lora_elrobot.sh").write_text(f"#!/usr/bin/env bash\nsleep 2\nexit {exit_code}\n", encoding="utf-8")

    local_launch = launch_cmd.replace("/content", str(fake_content))
    local_poll = poll_cmd.replace("/content", str(fake_content))

    r = subprocess.run(["bash", "-lc", local_launch], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr

    # Within 1.5s, POLL_CMD must report ALIVE (would fail with DEAD under 9f924c1's rm && ... & race)
    saw_alive = False
    for _ in range(15):
        p = subprocess.run(["bash", "-lc", local_poll], capture_output=True, text=True, check=False)
        if p.stdout.strip() == "ALIVE":
            saw_alive = True
            break
        time.sleep(0.1)
    assert saw_alive, f"expected ALIVE while job running; last poll={p.stdout!r} pid_exists={(fake_content / 'run.pid').exists()}"

    # After job finishes (~2s), POLL_CMD must report RUNRC=<exit_code>
    saw_rc = None
    for _ in range(40):
        p = subprocess.run(["bash", "-lc", local_poll], capture_output=True, text=True, check=False)
        if p.stdout.strip().startswith("RUNRC="):
            saw_rc = p.stdout.strip()
            break
        time.sleep(0.1)
    assert saw_rc == f"RUNRC={exit_code}", f"expected RUNRC={exit_code}, got {saw_rc!r}"


def test_run_eval_r4_guards_adapter_fingerprint_and_eval_summary_compat(tmp_path):
    if not (RUN_EVAL_R4.is_file() and REAL_DS.is_dir() and REAL_E_JSON.is_file()):
        pytest.skip("run_eval_r4.sh or train_main dataset not present on this machine")
    assert subprocess.run(["bash", "-n", str(RUN_EVAL_R4)], check=False).returncode == 0

    ckpt_root = tmp_path / "pi05_fake"
    step_dir = ckpt_root / "checkpoints" / "000300"
    pm = step_dir / "pretrained_model"
    pm.mkdir(parents=True)
    (ckpt_root / "checkpoints" / "last").symlink_to(step_dir)
    (pm / "adapter_model.safetensors").write_bytes(b"fake-adapter-weights")
    (pm / "adapter_config.json").write_text(json.dumps({"r": 16, "base_model_name_or_path": "lerobot/pi05_base"}))
    (pm / "config.json").write_text(json.dumps({"type": "pi05", "use_peft": True}))
    (pm / "train_config.json").write_text(json.dumps({"dataset": {"root": "/content/ds_main/dice_base"}, "steps": 300}))

    info_sha = hashlib.sha256((REAL_DS / "dice_base" / "meta" / "info.json").read_bytes()).hexdigest()
    js_sha = hashlib.sha256((REAL_DS / "dice_base" / "meta" / "elrobot_joint_state.json").read_bytes()).hexdigest()
    fp_path = pm / "dataset_fingerprint.json"
    fp_path.write_text(json.dumps({"info_json_sha256": info_sha, "joint_state_meta_sha256": js_sha}))

    base_cmd = [
        "bash", str(RUN_EVAL_R4), str(REPO), "kitchen_mesh", str(pm), str(REAL_DS), str(REAL_E_JSON), "v5b_visual",
        "--knife-material", "realistic_stainless", "--robot-material", "white_painted", "--check-ckpt",
    ]
    ok = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
    assert ok.returncode == 0, ok.stderr + ok.stdout
    assert "is_peft=1" in ok.stdout
    assert "--n-action-steps 20" in ok.stdout
    assert "--knife-material realistic_stainless" in ok.stdout
    assert "--robot-material white_painted" in ok.stdout

    # Corrupted fingerprint -> refused
    fp_path.write_text(json.dumps({"info_json_sha256": "0" * 64, "joint_state_meta_sha256": js_sha}))
    bad_fp = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
    assert bad_fp.returncode == 1 and "fingerprint" in bad_fp.stderr

    # Missing adapter_config.json -> refused
    fp_path.write_text(json.dumps({"info_json_sha256": info_sha, "joint_state_meta_sha256": js_sha}))
    (pm / "adapter_config.json").unlink()
    bad_ad = subprocess.run(base_cmd, capture_output=True, text=True, check=False)
    assert bad_ad.returncode == 1 and "adapter_config.json" in bad_ad.stderr

    # --check-ceiling works on evaluation-only background (mailbox)
    (pm / "adapter_config.json").write_text(json.dumps({"r": 16, "base_model_name_or_path": "lerobot/pi05_base"}))
    ceil_dir = tmp_path / "ceil"
    ceil_dir.mkdir()
    e_commit7 = json.loads(REAL_E_JSON.read_text())["common"]["commit"][:7]
    (ceil_dir / f"ceilingB_{e_commit7}_mailbox_seed2000.verdict.txt").write_text("PASS\n")
    ceil_ok = subprocess.run(
        ["bash", str(RUN_EVAL_R4), str(REPO), "mailbox", str(pm), str(REAL_DS), str(REAL_E_JSON), "v5b_visual", "--check-ceiling"],
        capture_output=True, text=True, env=dict(os.environ, RUN_EVAL_CEIL_DIR=str(ceil_dir)), check=False,
    )
    assert ceil_ok.returncode == 0, ceil_ok.stderr + ceil_ok.stdout

    # elrobot_eval_summary.py accepts schema elrobot_eval_run/v1 with additive pi05 + material keys
    import elrobot_eval_summary as EES
    assert EES.RUN_SCHEMA == "elrobot_eval_run/v1"
    er_dir = tmp_path / "chunk_00900"
    er_dir.mkdir()
    (er_dir / "eval_run.json").write_text(json.dumps({
        "schema": "elrobot_eval_run/v1",
        "background": "kitchen_mesh",
        "background_index": 0,
        "checkpoint": str(pm),
        "checkpoint_md5": "0" * 32,
        "policy_type": "pi05",
        "is_peft": True,
        "adapter": {"r": 16},
        "n_action_steps": 20,
        "task": "dice the tofu on the board into a grid of cubes",
        "knife_material": "realistic_stainless",
        "robot_material": "white_painted",
        "e_file": {"path": str(REAL_E_JSON), "sha256": hashlib.sha256(REAL_E_JSON.read_bytes()).hexdigest(), "E_s": 30.0},
        "seeds": [900, 1],
        "commit": "0" * 40,
        "knife": "v5b_visual",
    }))
    loaded = json.loads((er_dir / "eval_run.json").read_text())
    assert loaded["schema"] == EES.RUN_SCHEMA


def test_pi05_lora_elrobot_output_dir_guard_and_train_rc_order(tmp_path):
    """Stub lerobot-train enforcing LeRobot 0.6.1 configs/train.py:259 FileExistsError on existing --output_dir.

    Verifies:
      1. Fixed pi05_lora_elrobot.sh passes a non-existent subdir (<output_dir>/run) and copies
         dataset_fingerprint.json into checkpoints/*/pretrained_model/.
      2. If <output_dir>/run already exists, script exits rc=95 before calling lerobot-train.
      3. On non-zero TRAIN_RC, PI05-DONE rc=<TRAIN_RC> train_failed is emitted before Blocker A check.
    """
    fake_m = tmp_path / "miniforge3"
    (fake_m / "bin").mkdir(parents=True)
    (fake_m / "envs" / "lerobot" / "bin").mkdir(parents=True)

    mamba = fake_m / "bin" / "mamba"
    mamba.write_text("#!/usr/bin/env bash\nexit 0\n")
    mamba.chmod(0o755)

    # Stub python: no-op pip install, snapshot_download, and GPU paired_eval/inference_bench; delegate rest to real python.
    py = fake_m / "envs" / "lerobot" / "bin" / "python"
    py.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi
        if [ "$1" = "-c" ] && [[ "$2" == *snapshot_download* ]]; then exit 0; fi
        if [[ "$1" == *paired_eval_pi05.py ]]; then
          exit 0
        fi
        if [ "$1" = "-" ] && [[ "${{5:-}}" == *inference_bench.json ]]; then
          printf '{{"stub": true}}\\n' > "$5"
          exit 0
        fi
        exec "{sys.executable}" "$@"
    """))
    py.chmod(0o755)

    calls_log = tmp_path / "lerobot_train_calls.log"
    lt = fake_m / "envs" / "lerobot" / "bin" / "lerobot-train"
    lt.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import os, sys
        from pathlib import Path
        with open({str(calls_log)!r}, "a") as fh:
            fh.write(" ".join(sys.argv[1:]) + "\\n")
        if os.environ.get("STUB_FAIL_RC"):
            print("Simulated CUDA OOM at step 0")
            sys.exit(int(os.environ["STUB_FAIL_RC"]))
        out_dir = None
        for a in sys.argv[1:]:
            if a.startswith("--output_dir="):
                out_dir = Path(a.split("=", 1)[1])
        if out_dir is not None and out_dir.is_dir():
            raise FileExistsError(
                f"Output directory {{out_dir}} already exists and resume is False. "
                f"Please change your output directory so that {{out_dir}} is not overwritten."
            )
        pm = out_dir / "checkpoints" / "000150" / "pretrained_model"
        pm.mkdir(parents=True, exist_ok=True)
        (pm / "adapter_config.json").write_text('{{"target_modules": ["q_proj", "v_proj"]}}\\n')
        print("Loaded state dict from model.safetensors")
        print("step:10 loss:0.50 mem_gb:12.3")
        print("step:150 loss:0.12 mem_gb:12.4")
    """))
    lt.chmod(0o755)

    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')

    sh = COLAB / "pi05_lora_elrobot.sh"
    base_env = dict(os.environ, PI05_MINIFORGE_DIR=str(fake_m), HF_HUB_CACHE=str(tmp_path / "hf_cache"))

    # 1) Normal run passes with non-existent <out>/run and preserves checkpoint fingerprint placement
    out1 = tmp_path / "out_ok"
    r1 = subprocess.run(
        ["bash", str(sh), "--mode", "smoke", "--dataset-root", str(ds), "--output-dir", str(out1)],
        capture_output=True, text=True, env=base_env, check=False,
    )
    assert r1.returncode == 0, (out1 / "pi05_setup_and_run.out").read_text() if (out1 / "pi05_setup_and_run.out").exists() else r1.stderr
    assert (out1 / "dataset_fingerprint.json").is_file()
    assert (out1 / "run" / "checkpoints" / "000150" / "pretrained_model" / "dataset_fingerprint.json").is_file()
    summary = json.loads((out1 / "train_summary.json").read_text())
    assert summary["train_rc"] == 0 and summary["n_logged_steps"] == 2

    # 2) Pre-existing <out>/run stops with rc=95 BEFORE invoking lerobot-train
    out2 = tmp_path / "out_exists"
    (out2 / "run").mkdir(parents=True)
    calls_before = len(calls_log.read_text().splitlines())
    r2 = subprocess.run(
        ["bash", str(sh), "--mode", "smoke", "--dataset-root", str(ds), "--output-dir", str(out2)],
        capture_output=True, text=True, env=base_env, check=False,
    )
    assert r2.returncode == 95
    assert "PI05-DONE rc=95 output_dir_exists" in (out2 / "pi05_setup_and_run.out").read_text()
    assert len(calls_log.read_text().splitlines()) == calls_before

    # 3) Non-zero TRAIN_RC reports train_failed + tail of train_pi05.log BEFORE Blocker A check
    out3 = tmp_path / "out_fail"
    r3 = subprocess.run(
        ["bash", str(sh), "--mode", "smoke", "--dataset-root", str(ds), "--output-dir", str(out3)],
        capture_output=True, text=True, env=dict(base_env, STUB_FAIL_RC="2"), check=False,
    )
    assert r3.returncode == 2
    setup_txt = (out3 / "pi05_setup_and_run.out").read_text()
    assert "PI05-DONE rc=2 train_failed" in setup_txt
    assert "Simulated CUDA OOM at step 0" in setup_txt
    assert "missing_load_confirm" not in setup_txt


def test_launch_pi05_colab_early_fail_small_artifacts_and_ckpt_layout(tmp_path):
    """Verify (1) early failure before LeRobot creates run/ still pulls small artifacts, and
    (2) rc=0 pulls checkpoints from <REMOTE_OUT>/run into unchanged local layout
    <LOCAL_PULL>/checkpoints/<step>/pretrained_model/ + dataset_fingerprint.json."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-06 21:12 스모크 r5 GO (코디네이터)\n")
    ds = tmp_path / "ds_main"
    (ds / "dice_base" / "meta").mkdir(parents=True)
    (ds / "dice_base" / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "dice_base" / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}\n")

    def run_case(tag: str, run_rc: int):
        d = tmp_path / tag
        d.mkdir()
        rem = d / "remote_content"
        rem_out = rem / "train" / "pi05_smoke_r5"
        rem_out.mkdir(parents=True)
        (rem / "run.pid").write_text("1234\n")
        (rem / "run.rc").write_text(f"{run_rc}\n")
        (rem / "run_launch.out").write_text("")
        (rem_out / "pi05_setup_and_run.out").write_text(f"setup log for {tag}\n")
        (rem_out / "train_pi05.log").write_text(f"train log for {tag}\n")
        (rem_out / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')
        if run_rc == 0:
            pm = rem_out / "run" / "checkpoints" / "000150" / "pretrained_model"
            pm.mkdir(parents=True)
            (pm / "adapter_model.safetensors").write_bytes(b"weights")
            (pm / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')

        act = d / "active.flag"
        stub = d / "fake_colab"
        stub.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env bash
            case "$1" in
              usage)
                if [ -f "{act}" ]; then
                  echo "Usage rate: 2.73/hr"
                  echo "Active assignments: 1"
                else
                  echo "Usage rate: 0.00/hr"
                  echo "Active assignments: 0"
                fi
                ;;
              sessions)
                [ -f "{act}" ] && echo "[pi05-elrobot-s5] m-s-{tag} | Hardware: L4 | Running"
                exit 0
                ;;
              new) touch "{act}"; exit 0 ;;
              stop) rm -f "{act}"; exit 0 ;;
              upload) exit 0 ;;
              ssh)
                shift 3
                [ "$1" = "--" ] && shift
                cmd="$*"
                case "$cmd" in
                  *"cat > /content/"*) cat >/dev/null; exit 0 ;;
                  *"sha256sum -c /content/manifest.sha256"*) exit 0 ;;
                  *"RUNRC="*) echo "RUNRC={run_rc}"; exit 0 ;;
                  *"tar -cf /content/small_artifacts.tar"*)
                    tar -cf "{rem}/small_artifacts.tar" --ignore-failed-read -C "{rem}" run.rc run.pid run_launch.out -C "{rem_out}" train_summary.json train_pi05.log pi05_setup_and_run.out inference_bench.json 2>/dev/null || true
                    exit 0 ;;
                  *"tar -cf /content/checkpoints.tar"*)
                    # Enforce exact -C <REMOTE_OUT>/run checkpoints -C <REMOTE_OUT> dataset_fingerprint.json contract
                    [[ "$cmd" == *"-C '/content/train/pi05_smoke_r5/run' checkpoints -C '/content/train/pi05_smoke_r5' dataset_fingerprint.json"* ]] || exit 88
                    tar -cf "{rem}/checkpoints.tar" -C "{rem_out}/run" checkpoints -C "{rem_out}" dataset_fingerprint.json
                    exit 0 ;;
                  *"sha256sum"*"small_artifacts.tar"*)
                    sha=$(sha256sum "{rem}/small_artifacts.tar" | awk '{{print $1}}')
                    echo "SHA256=$sha"
                    exit 0 ;;
                  *"sha256sum"*"checkpoints.tar"*)
                    sha=$(sha256sum "{rem}/checkpoints.tar" | awk '{{print $1}}')
                    echo "SHA256=$sha"
                    exit 0 ;;
                  "cat /content/small_artifacts.tar") cat "{rem}/small_artifacts.tar"; exit 0 ;;
                  "cat /content/checkpoints.tar") cat "{rem}/checkpoints.tar"; exit 0 ;;
                  *) exit 0 ;;
                esac
                ;;
            esac
        """))
        stub.chmod(0o755)
        pull = d / "pull"
        env = dict(
            os.environ,
            PI05_DECISIONS_FILE=str(dec),
            PI05_PY=sys.executable,
            PI05_LOCAL_DS=str(ds),
            PI05_LOCAL_TOK=str(tok),
            PI05_COLAB_BIN=str(stub),
            PI05_LOCAL_PULL=str(pull),
            PI05_POLL_S="1",
        )
        r = subprocess.run(
            ["bash", str(launch_sh), "smoke", "pi05-elrobot-s5", "--run-tag", "r5", "--go", "--decision-ts", "2026-12-06 21:12"],
            capture_output=True, text=True, env=env, check=False,
        )
        return r, pull

    # (1) Early failure (rc=1, no run/ dir) still pulls setup + train logs
    r_fail, pull_fail = run_case("early_fail", 1)
    assert r_fail.returncode == 1, r_fail.stdout + r_fail.stderr
    assert "setup log for early_fail" in (pull_fail / "logs" / "pi05_setup_and_run.out").read_text()
    assert "train log for early_fail" in (pull_fail / "logs" / "train_pi05.log").read_text()
    assert not (pull_fail / "checkpoints.tar").exists()

    # (2) Success (rc=0) extracts checkpoints into unchanged local layout
    r_ok, pull_ok = run_case("ok_layout", 0)
    assert r_ok.returncode == 0, r_ok.stdout + r_ok.stderr
    assert (pull_ok / "checkpoints" / "000150" / "pretrained_model" / "adapter_model.safetensors").is_file()
    assert (pull_ok / "checkpoints" / "000150" / "pretrained_model" / "dataset_fingerprint.json").is_file()
    assert (pull_ok / "dataset_fingerprint.json").is_file()
    assert not (pull_ok / "run").exists()


@pytest.mark.parametrize(
    "case_name,ds_behavior,expected_rc,expected_ds_attempts,expect_train",
    [
        ("rc255_then_ok", "255_then_ok", 0, 2, True),
        ("rc255_then_255", "255_then_255", 255, 2, False),
        ("rc124_no_retry", "124", 124, 1, False),
        ("rc1_no_retry", "1", 1, 1, False),
        ("sha_mismatch_no_retry", "sha_mismatch", 1, 1, False),
    ],
)
def test_ssh_upload_stream_retry_policy(tmp_path, case_name, ds_behavior, expected_rc, expected_ds_attempts, expect_train):
    """Verify bounded 1-retry (2 total attempts, 5s wait) on initial rc=255 only, per-attempt partial +
    remote sha256/mv protection, no retry on non-255/sha mismatch, skip pull_small_artifacts on upload failure,
    and clean runtime stop."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-06 21:40 스모크 r6 GO (코디네이터)\n")
    ds = tmp_path / "ds_main"
    (ds / "dice_base" / "meta").mkdir(parents=True)
    (ds / "dice_base" / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "dice_base" / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    (ds / "dice_base" / "payload.bin").write_bytes(b"ELROBOT_TOFU_DATA_" * 400)
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}\n")

    rem = tmp_path / "remote_content"
    rem_out = rem / "train" / "pi05_smoke_r6"
    rem_out.mkdir(parents=True)
    (rem / "run.pid").write_text("1234\n")
    (rem / "run.rc").write_text("0\n")
    (rem / "run_launch.out").write_text("")
    (rem_out / "pi05_setup_and_run.out").write_text("ok\n")
    (rem_out / "train_pi05.log").write_text("Loaded state dict from model.safetensors\n")
    (rem_out / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')
    pm = rem_out / "run" / "checkpoints" / "000150" / "pretrained_model"
    pm.mkdir(parents=True)
    (pm / "adapter_model.safetensors").write_bytes(b"weights")
    (pm / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')

    act = tmp_path / "active.flag"
    calls_log = tmp_path / "calls.log"
    ds_attempts_file = tmp_path / "ds_attempts.txt"
    ds_cmds_file = tmp_path / "ds_cmds.txt"
    ds_stdin_hashes = tmp_path / "ds_stdin_hashes.txt"
    stub = tmp_path / "fake_colab"
    stub.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{calls_log}"
        case "$1" in
          usage)
            if [ -f "{act}" ]; then
              echo "Usage rate: 2.73/hr"
              echo "Active assignments: 1"
            else
              echo "Usage rate: 0.00/hr"
              echo "Active assignments: 0"
            fi
            ;;
          sessions)
            [ -f "{act}" ] && echo "[pi05-elrobot-s6] m-s-{case_name} | Hardware: L4 | Running"
            exit 0
            ;;
          new) touch "{act}"; exit 0 ;;
          stop) rm -f "{act}"; exit 0 ;;
          upload) exit 0 ;;
          ssh)
            shift 3
            [ "$1" = "--" ] && shift
            cmd="$*"
            case "$cmd" in
              *"cat >"*"/content/dataset.tar"*)
                n=0
                [ -f "{ds_attempts_file}" ] && n=$(cat "{ds_attempts_file}")
                n=$((n + 1))
                echo "$n" > "{ds_attempts_file}"
                echo "$cmd" >> "{ds_cmds_file}"
                # Read full stdin into temp file so we can verify identical bytes from offset 0 across retries
                tmp_in=$(mktemp)
                cat > "$tmp_in"
                sha256sum "$tmp_in" | awk '{{print $1}}' >> "{ds_stdin_hashes}"
                local_cmd="${{cmd//\\/content/{rem}}}"
                if [ "{ds_behavior}" = "255_then_ok" ] && [ "$n" -eq 1 ]; then
                  head -c 100 "$tmp_in" > "{rem}/stale_partial_sim"
                  rm -f "$tmp_in"
                  echo "Connection to colab-runtime closed by remote host." >&2
                  exit 255
                elif [ "{ds_behavior}" = "255_then_255" ]; then
                  rm -f "$tmp_in"
                  exit 255
                elif [ "{ds_behavior}" = "124" ]; then
                  rm -f "$tmp_in"
                  exit 124
                elif [ "{ds_behavior}" = "1" ]; then
                  rm -f "$tmp_in"
                  exit 1
                elif [ "{ds_behavior}" = "sha_mismatch" ]; then
                  # Feed truncated bytes into the REAL remote command to verify sha256 check refuses mv
                  head -c 100 "$tmp_in" | bash -c "$local_cmd"
                  rc=$?
                  rm -f "$tmp_in"
                  exit "$rc"
                else
                  bash -c "$local_cmd" < "$tmp_in"
                  rc=$?
                  rm -f "$tmp_in"
                  exit "$rc"
                fi
                ;;
              *"cat >"*"/content/tokenizer.tar"*)
                local_cmd="${{cmd//\\/content/{rem}}}"
                bash -c "$local_cmd"
                exit $?
                ;;
              *"sha256sum -c manifest.sha256"*) exit 0 ;;
              *"RUNRC="*) echo "RUNRC=0"; exit 0 ;;
              *"tar -cf /content/small_artifacts.tar"*)
                tar -cf "{rem}/small_artifacts.tar" --ignore-failed-read -C "{rem}" run.rc run.pid run_launch.out -C "{rem_out}" train_summary.json train_pi05.log pi05_setup_and_run.out inference_bench.json 2>/dev/null || true
                exit 0 ;;
              *"tar -cf /content/checkpoints.tar"*)
                tar -cf "{rem}/checkpoints.tar" -C "{rem_out}/run" checkpoints -C "{rem_out}" dataset_fingerprint.json
                exit 0 ;;
              *"sha256sum"*"small_artifacts.tar"*)
                echo "SHA256=$(sha256sum "{rem}/small_artifacts.tar" | awk '{{print $1}}')"
                exit 0 ;;
              *"sha256sum"*"checkpoints.tar"*)
                echo "SHA256=$(sha256sum "{rem}/checkpoints.tar" | awk '{{print $1}}')"
                exit 0 ;;
              "cat /content/small_artifacts.tar") cat "{rem}/small_artifacts.tar"; exit 0 ;;
              "cat /content/checkpoints.tar") cat "{rem}/checkpoints.tar"; exit 0 ;;
              *) exit 0 ;;
            esac
            ;;
        esac
    """))
    stub.chmod(0o755)

    pull = tmp_path / "pull"
    env = dict(
        os.environ,
        PI05_DECISIONS_FILE=str(dec),
        PI05_PY=sys.executable,
        PI05_LOCAL_DS=str(ds),
        PI05_LOCAL_TOK=str(tok),
        PI05_COLAB_BIN=str(stub),
        PI05_LOCAL_PULL=str(pull),
        PI05_UPLOAD_RETRY_WAITS="5",
        WATCH_POLL_S="1",
    )
    r = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s6", "--run-tag", "r6", "--go", "--decision-ts", "2026-12-06 21:40"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r.returncode == expected_rc, r.stdout + r.stderr
    assert int(ds_attempts_file.read_text().strip()) == expected_ds_attempts
    calls = calls_log.read_text().splitlines()
    assert any(c.startswith("stop -s pi05-elrobot-s6") for c in calls)
    assert "file=dataset.tar" in r.stderr and "bytes=" in r.stderr and "attempt=1/2" in r.stderr

    # Verify remote commands use per-attempt partials and sha256 verification before mv
    ds_cmds = ds_cmds_file.read_text().splitlines()
    assert all("sha256sum" in c and "mv -f" in c for c in ds_cmds)
    if expected_ds_attempts == 2:
        assert ".partial.a1." in ds_cmds[0] and ".partial.a2." in ds_cmds[1]
        hashes = ds_stdin_hashes.read_text().splitlines()
        assert len(hashes) == 2 and hashes[0] == hashes[1], "retry must re-read identical bytes from offset 0"

    if expect_train:
        assert (rem / "dataset.tar").is_file()
        assert hashlib.sha256((rem / "dataset.tar").read_bytes()).hexdigest() == ds_stdin_hashes.read_text().splitlines()[-1]
        assert any("setsid nohup" in c for c in calls)
    else:
        assert not (rem / "dataset.tar").exists()
        assert not any("setsid nohup" in c for c in calls), "must not launch training after upload failure"
        assert not any("small_artifacts.tar" in c for c in calls), "must skip pull_small_artifacts before training launch"
        if ds_behavior == "sha_mismatch":
            assert not list(rem.glob("dataset.tar.partial*")), "failed partial must be cleaned up on sha mismatch"


def test_ssh_upload_stream_budget_clamp_and_zero_budget(tmp_path):
    """Verify combined upload budget across 2 attempts is never reset, retry sleep + timeout are clamped by
    min(file_rem, run_rem), and zero remaining CU budget stops with rc=124 before any upload or training."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-06 21:40 스모크 r6 GO (코디네이터)\n")
    ds = tmp_path / "ds_main"
    (ds / "dice_base" / "meta").mkdir(parents=True)
    (ds / "dice_base" / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "dice_base" / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}\n")

    def run_budget_case(tag: str, rate_after: str, upload_tmo: str, sleep_a1: int, sleep_a2: int):
        d = tmp_path / tag
        d.mkdir()
        act = d / "active.flag"
        calls = d / "calls.log"
        cnt = d / "ds_cnt.txt"
        stub = d / "fake_colab"
        stub.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env bash
            echo "$*" >> "{calls}"
            case "$1" in
              usage)
                if [ -f "{act}" ]; then
                  echo "Usage rate: {rate_after}/hr"
                  echo "Active assignments: 1"
                else
                  echo "Usage rate: 0.00/hr"
                  echo "Active assignments: 0"
                fi
                ;;
              sessions)
                [ -f "{act}" ] && echo "[pi05-elrobot-sb] m-s-{tag} | Hardware: L4 | Running"
                exit 0
                ;;
              new) touch "{act}"; exit 0 ;;
              stop) rm -f "{act}"; exit 0 ;;
              upload) exit 0 ;;
              ssh)
                shift 3
                [ "$1" = "--" ] && shift
                cmd="$*"
                if [[ "$cmd" == *"/content/dataset.tar"* ]]; then
                  n=0; [ -f "{cnt}" ] && n=$(cat "{cnt}"); n=$((n + 1)); echo "$n" > "{cnt}"
                  cat >/dev/null
                  if [ "$n" -eq 1 ]; then
                    sleep {sleep_a1}
                    exit 255
                  else
                    sleep {sleep_a2}
                    exit 0
                  fi
                fi
                exit 0
                ;;
            esac
        """))
        stub.chmod(0o755)
        env = dict(
            os.environ,
            PI05_DECISIONS_FILE=str(dec),
            PI05_PY=sys.executable,
            PI05_LOCAL_DS=str(ds),
            PI05_LOCAL_TOK=str(tok),
            PI05_COLAB_BIN=str(stub),
            PI05_LOCAL_PULL=str(d / "pull"),
            PI05_UPLOAD_RETRY_WAITS="5",
            PI05_UPLOAD_TIMEOUT_S=upload_tmo,
        )
        r = subprocess.run(
            ["bash", str(launch_sh), "smoke", "pi05-elrobot-sb", "--run-tag", "r6", "--go", "--decision-ts", "2026-12-06 21:40"],
            capture_output=True, text=True, env=env, check=False,
        )
        n_att = int(cnt.read_text().strip()) if cnt.exists() else 0
        return r, n_att, calls.read_text().splitlines()

    # (a) Combined 2-attempt upload budget: 9s total, attempt 1 takes 2s -> 5s wait -> attempt 2 clamped to <=2s and times out (rc=124)
    r_a, n_a, calls_a = run_budget_case("clamp_a2", "2.73", "9", sleep_a1=2, sleep_a2=10)
    assert r_a.returncode == 124, r_a.stdout + r_a.stderr
    assert n_a == 2
    assert "attempt=2/2" in r_a.stderr and "eff_timeout_s=" in r_a.stderr
    assert not any("setsid nohup" in c for c in calls_a)
    assert any(c.startswith("stop -s pi05-elrobot-sb") for c in calls_a)

    # (b) Remaining upload budget <= 5s retry wait (4s total, attempt 1 takes 1s -> 3s left <= 5s): stops immediately rc=124 without retry
    r_b, n_b, calls_b = run_budget_case("no_wait_budget", "2.73", "4", sleep_a1=1, sleep_a2=0)
    assert r_b.returncode == 124, r_b.stdout + r_b.stderr
    assert n_b == 1
    assert not any("setsid nohup" in c for c in calls_b)
    assert any(c.startswith("stop -s pi05-elrobot-sb") for c in calls_b)

    # (c) Zero remaining CU budget (STOP_CU=1.4 / 100000 CU/h -> 0s run_rem): stops rc=124 with 0 upload & 0 train calls
    r_c, n_c, calls_c = run_budget_case("zero_cu_budget", "100000.00", "1800", sleep_a1=0, sleep_a2=0)
    assert r_c.returncode == 124, r_c.stdout + r_c.stderr
    assert n_c == 0
    assert not any("setsid nohup" in c for c in calls_c)
    assert any(c.startswith("stop -s pi05-elrobot-sb") for c in calls_c)


def test_pi05_lora_alpha16_and_dry_run_paired_eval(tmp_path):
    """Verify --peft.lora_alpha=16 is passed to lerobot-train, recorded in train_summary.json,
    and both pi05_lora_elrobot.sh and launch_pi05_colab.sh --dry-run advertise lora_alpha=16 + paired_eval."""
    sh = COLAB / "pi05_lora_elrobot.sh"
    launch_sh = COLAB / "launch_pi05_colab.sh"

    dry_lora = subprocess.check_output(["bash", str(sh), "--mode", "smoke", "--dry-run"], text=True)
    assert "lora_alpha=16" in dry_lora and "paired_eval=enabled" in dry_lora
    dry_launch = subprocess.check_output(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-smoke-r7", "--run-tag", "r7", "--dry-run"], text=True,
    )
    assert "lora_alpha=16" in dry_launch and "paired_eval=enabled" in dry_launch
    assert "paired_eval_pi05.py" in dry_launch and "paired_eval.json" in dry_launch

    fake_m = tmp_path / "miniforge3"
    (fake_m / "bin").mkdir(parents=True)
    (fake_m / "envs" / "lerobot" / "bin").mkdir(parents=True)
    mamba = fake_m / "bin" / "mamba"
    mamba.write_text("#!/usr/bin/env bash\nexit 0\n")
    mamba.chmod(0o755)
    py = fake_m / "envs" / "lerobot" / "bin" / "python"
    py.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi
        if [ "$1" = "-c" ] && [[ "$2" == *snapshot_download* ]]; then exit 0; fi
        exec "{sys.executable}" "$@"
    """))
    py.chmod(0o755)

    lt_args = tmp_path / "lt_args.txt"
    lt = fake_m / "envs" / "lerobot" / "bin" / "lerobot-train"
    lt.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys
        from pathlib import Path
        Path({str(lt_args)!r}).write_text(" ".join(sys.argv[1:]) + "\\n")
        out_dir = Path([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--output_dir=")][0])
        pm = out_dir / "checkpoints" / "000150" / "pretrained_model"
        pm.mkdir(parents=True, exist_ok=True)
        (pm / "adapter_config.json").write_text(json.dumps({{"r": 16, "lora_alpha": 16, "target_modules": ["q_proj"]}}))
        print("Loaded state dict from model.safetensors")
        print("step:10 loss:0.50 mem_gb:10.0")
    """))
    lt.chmod(0o755)

    stub_eval = tmp_path / "stub_paired_eval.py"
    stub_eval.write_text(textwrap.dedent("""\
        import json, sys
        from pathlib import Path
        args = sys.argv[1:]
        out_j = Path(args[args.index("--out-json") + 1])
        bench_j = Path(args[args.index("--bench-json") + 1])
        out_j.write_text(json.dumps({"schema": "elrobot_pi05_paired_eval/v1", "verdict": {"overall": "PASS"}}))
        bench_j.write_text(json.dumps({"stub": True}))
    """))

    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    out_dir = tmp_path / "out_r7"
    r = subprocess.run(
        ["bash", str(sh), "--mode", "smoke", "--dataset-root", str(ds), "--output-dir", str(out_dir)],
        capture_output=True, text=True,
        env=dict(
            os.environ,
            PI05_MINIFORGE_DIR=str(fake_m),
            HF_HUB_CACHE=str(tmp_path / "hf_cache"),
            PI05_PAIRED_EVAL_PY=str(stub_eval),
        ),
        check=False,
    )
    assert r.returncode == 0, (out_dir / "pi05_setup_and_run.out").read_text() if (out_dir / "pi05_setup_and_run.out").exists() else r.stderr
    assert "--peft.lora_alpha=16" in lt_args.read_text()
    summary = json.loads((out_dir / "train_summary.json").read_text())
    assert summary["lora_alpha"] == 16
    assert (out_dir / "paired_eval.json").is_file()
    assert (out_dir / "inference_bench.json").is_file()


@pytest.mark.parametrize(
    "case_name,d_shift,d_noise,r_noise,inject_nan,expected_overall",
    [
        ("pass_clear_drop", -0.05, 0.02, 0.0001, False, "PASS"),
        ("fail_positive_shift", 0.02, 0.01, 0.0001, False, "FAIL"),
        ("fail_weak_t_stat", -0.001, 0.05, 0.00001, False, "FAIL"),
        ("inconclusive_large_repeat_noise", -0.05, 0.02, 0.01, False, "INCONCLUSIVE"),
        ("fail_non_finite_c1", -0.05, 0.02, 0.0, True, "FAIL"),
    ],
)
def test_paired_eval_judge_boundaries(case_name, d_shift, d_noise, r_noise, inject_nan, expected_overall):
    """Verify fixed pre-registered paired_eval judgement boundaries (c1)/(c2)/(c3)."""
    import importlib.util
    import numpy as np

    spec = importlib.util.spec_from_file_location("paired_eval_pi05", COLAB / "paired_eval_pi05.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(12345)
    n = 128
    l_before = rng.uniform(0.3, 0.6, size=n)
    # Center noise so sample mean equals d_shift exactly
    eps = rng.normal(0.0, 1.0, size=n)
    eps = (eps - eps.mean()) / (eps.std(ddof=1) + 1e-12) * d_noise
    l_after = l_before + d_shift + eps
    l_repeat = l_before + np.full(n, r_noise)
    if inject_nan:
        l_after = l_after.copy()
        l_after[7] = float("nan")

    v = mod.judge_paired_eval(l_before.tolist(), l_repeat.tolist(), l_after.tolist())
    assert v["overall"] == expected_overall, (case_name, v)
    assert v["c1_all_finite"] is (not inject_nan)


def test_paired_eval_toy_model_fixed_noise_and_r6_failure_isolation():
    """Verify with a real PyTorch toy model on CPU that:
      1. Fixed (noise, time) injection makes P0a and P0b match identically (mean|r|==0, max|r|==0).
      2. Enabling the trained adapter produces distinct losses and PASS when loss drops.
      3. An exception inside optional record-only r6_eval_fn does NOT affect the verdict.
    """
    import contextlib
    import importlib.util
    import torch

    spec = importlib.util.spec_from_file_location("paired_eval_pi05", COLAB / "paired_eval_pi05.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _ToyCore(torch.nn.Module):
        def sample_noise(self, shape, device):
            return torch.randn(shape, device=device)

        def sample_time(self, bsize, device):
            return torch.rand(bsize, device=device)

    class _ToyPeftPolicy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = _ToyCore()
            self.adapter_enabled = True
            self.base_scale = 0.0
            self.adapter_delta = 1.0  # pushes prediction closer to target

        @contextlib.contextmanager
        def disable_adapter(self):
            prev = self.adapter_enabled
            self.adapter_enabled = False
            try:
                yield
            finally:
                self.adapter_enabled = prev

        def forward(self, batch, reduction="none"):
            actions = batch["action"]
            noise = self.model.sample_noise(actions.shape, actions.device)
            t = self.model.sample_time(actions.shape[0], actions.device)
            # Flow-matching-like target u_t = noise - actions; adapter improves prediction of u_t
            target = noise - actions * t[:, None, None]
            scale = self.base_scale + (self.adapter_delta if self.adapter_enabled else 0.0)
            pred = noise - scale * actions * t[:, None, None]
            losses = (target - pred).pow(2)
            per_sample = losses.mean(dim=(1, 2))
            return per_sample, {"loss": float(per_sample.mean().item())}

    n_samples, batch_size, chunk_size, act_dim = 128, 8, 4, 3
    gen = torch.Generator().manual_seed(77)
    batches = [
        {"action": torch.randn((batch_size, chunk_size, act_dim), generator=gen) + 0.5}
        for _ in range(n_samples // batch_size)
    ]
    noise_all, time_all = mod.pregenerate_noise_and_time(n_samples, chunk_size, act_dim, seed=20261206)

    policy = _ToyPeftPolicy()

    def _broken_r6():
        raise RuntimeError("simulated corrupt r6 adapter")

    res = mod.run_paired_eval_passes(
        policy, policy.model, batches, noise_all, time_all, r6_eval_fn=_broken_r6,
    )
    assert res["r_stats"]["mean_abs"] == 0.0
    assert res["r_stats"]["max_abs"] == 0.0
    assert res["L_before"] == res["L_repeat"]
    assert res["L_after"] != res["L_before"]
    assert res["verdict"]["overall"] == "PASS", res["verdict"]
    assert res["r6_record_only"]["status"] == "error"
    assert "corrupt r6 adapter" in res["r6_record_only"]["error"]


def test_main_steps_save_freq_cap_cu_gates_and_dry_run(tmp_path):
    """Verify --main-steps/--save-freq range (1..10000, main only), --cap-cu (>30 refused, >15 requires
    literal cap=X in GO heading), defaults preserved, and dry-run reflects actual values."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text(
        "## 2026-12-07 00:20 본 학습 GO (코디네이터)\n"
        "## 2026-12-07 00:21 본 학습 GO cap=25 (코디네이터)\n"
    )
    env = dict(os.environ, PI05_DECISIONS_FILE=str(dec), PI05_PY=sys.executable)

    # Default main dry-run preserves 10000 / 2000 / 15.0 / 14.9 / salvage_reserve_s=300
    d_def = subprocess.check_output(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m1", "--run-tag", "r1", "--dry-run"],
        text=True, env=env,
    )
    assert "steps=10000 save_freq=2000" in d_def
    assert "cap_cu=15.0 stop_cu=14.9" in d_def
    assert "salvage_reserve_s=300" in d_def

    # Custom main steps / save_freq / cap_cu reflected in dry-run and LAUNCH_CMD
    d_cus = subprocess.check_output(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m1", "--run-tag", "r1",
         "--main-steps", "5500", "--save-freq", "1000", "--cap-cu", "25", "--dry-run"],
        text=True, env=env,
    )
    assert "steps=5500 save_freq=1000" in d_cus
    assert "cap_cu=25 stop_cu=24.9" in d_cus
    assert "--steps 5500 --decay-steps 5500 --save-freq 1000 --cap-cu 25" in d_cus

    # Invalid ranges and mode misuse -> rc=2
    for bad_args in (
        ["main", "pi05-elrobot-m1", "--run-tag", "r1", "--main-steps", "0", "--dry-run"],
        ["main", "pi05-elrobot-m1", "--run-tag", "r1", "--main-steps", "10001", "--dry-run"],
        ["main", "pi05-elrobot-m1", "--run-tag", "r1", "--save-freq", "0", "--dry-run"],
        ["main", "pi05-elrobot-m1", "--run-tag", "r1", "--save-freq", "10001", "--dry-run"],
        ["smoke", "pi05-elrobot-s1", "--run-tag", "r1", "--main-steps", "100", "--dry-run"],
        ["smoke", "pi05-elrobot-s1", "--run-tag", "r1", "--save-freq", "100", "--dry-run"],
        ["main", "pi05-elrobot-m1", "--run-tag", "r1", "--cap-cu", "30.1", "--dry-run"],
        ["main", "pi05-elrobot-m1", "--run-tag", "r1", "--cap-cu", "0.1", "--dry-run"],
    ):
        r = subprocess.run(["bash", str(launch_sh), *bad_args], capture_output=True, text=True, env=env, check=False)
        assert r.returncode == 2, (bad_args, r.returncode, r.stderr)

    # --cap-cu 25 without literal cap=25 in GO heading -> refused rc=2 (0 colab calls)
    stub = tmp_path / "stub_colab"
    calls_log = tmp_path / "calls.log"
    stub.write_text(f"#!/usr/bin/env bash\necho \"$@\" >> \"{calls_log}\"\nexit 0\n")
    stub.chmod(0o755)
    r_nocap = subprocess.run(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m1", "--run-tag", "r1",
         "--cap-cu", "25", "--go", "--decision-ts", "2026-12-07 00:20"],
        capture_output=True, text=True,
        env=dict(env, PI05_COLAB_BIN=str(stub), PI05_LOCAL_PULL=str(tmp_path / "p_nocap")),
        check=False,
    )
    assert r_nocap.returncode == 2 and "cap=25" in r_nocap.stderr
    assert not calls_log.exists()


@pytest.mark.parametrize(
    "scenario,expected_rc,expect_partial_step,expect_status",
    [
        ("budget_stop_inflight_and_final", 124, "002000", "salvaged"),
        ("run_rc_nonzero", 2, "001000", "salvaged"),
        ("dead_x2", 98, "001000", "salvaged"),
        ("salvage_fail_preserves_rc", 3, None, "salvage_failed"),
        ("rc0_layout_unchanged", 0, None, None),
    ],
)
def test_main_inflight_and_abnormal_exit_salvage(tmp_path, scenario, expected_rc, expect_partial_step, expect_status):
    """Verify main-mode in-flight partial checkpoint salvage (with retry on failure), abnormal-exit
    salvage (budget stop / RUN_RC!=0 / DEADx2), rc preservation when salvage fails, and unchanged rc=0 layout."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 00:25 본 학습 GO (코디네이터)\n")
    ds = tmp_path / "ds_main"
    (ds / "dice_base" / "meta").mkdir(parents=True)
    (ds / "dice_base" / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "dice_base" / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}\n")

    rem = tmp_path / "remote_content"
    rem_out = rem / "train" / "pi05_mat_r1"
    rem_out.mkdir(parents=True)
    (rem / "run.pid").write_text("4321\n")
    (rem / "run.rc").write_text(f"{expected_rc}\n")
    (rem / "run_launch.out").write_text("")
    (rem_out / "pi05_setup_and_run.out").write_text("ok\n")
    (rem_out / "train_pi05.log").write_text("ok\n")
    (rem_out / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')
    for st in ("001000", "002000"):
        pm = rem_out / "run" / "checkpoints" / st / "pretrained_model"
        pm.mkdir(parents=True)
        (pm / "adapter_model.safetensors").write_bytes(f"weights-{st}".encode())
        (pm / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')

    act = tmp_path / "active.flag"
    calls = tmp_path / "calls.log"
    poll_n = tmp_path / "poll_n.txt"
    partial_fails = tmp_path / "partial_fails.txt"
    stub = tmp_path / "fake_colab"
    stub.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{calls}"
        case "$1" in
          usage)
            if [ -f "{act}" ]; then
              echo "Usage rate: 2.73/hr"
              echo "Active assignments: 1"
            else
              echo "Usage rate: 0.00/hr"
              echo "Active assignments: 0"
            fi
            ;;
          sessions)
            [ -f "{act}" ] && echo "[pi05-elrobot-m1] m-s-{scenario} | Hardware: L4 | Running"
            exit 0
            ;;
          new) touch "{act}"; exit 0 ;;
          stop) rm -f "{act}"; exit 0 ;;
          upload) exit 0 ;;
          ssh)
            shift 3
            [ "$1" = "--" ] && shift
            cmd="$*"
            case "$cmd" in
              *"cat >"*"/content/"*)
                local_cmd="${{cmd//\\/content/{rem}}}"
                bash -c "$local_cmd"
                exit $? ;;
              *"sha256sum -c manifest.sha256"*) exit 0 ;;
              *"RUNRC="*)
                n=0; [ -f "{poll_n}" ] && n=$(cat "{poll_n}"); n=$((n + 1)); echo "$n" > "{poll_n}"
                if [ "{scenario}" = "budget_stop_inflight_and_final" ]; then
                  echo "ALIVE"
                elif [ "{scenario}" = "dead_x2" ]; then
                  echo "DEAD"
                elif [ "{scenario}" = "run_rc_nonzero" ]; then
                  echo "RUNRC=2"
                elif [ "{scenario}" = "salvage_fail_preserves_rc" ]; then
                  echo "RUNRC=3"
                else
                  echo "RUNRC=0"
                fi
                exit 0 ;;
              *"readlink"*"checkpoints/last"*)
                if [ "{scenario}" = "budget_stop_inflight_and_final" ] && [ -f "{rem}/partial_001000.tar" ]; then
                  echo "002000"
                else
                  echo "001000"
                fi
                exit 0 ;;
              *"tar -cf"*"/content/partial_"*)
                if [ "{scenario}" = "salvage_fail_preserves_rc" ]; then
                  exit 1
                fi
                if [ "{scenario}" = "budget_stop_inflight_and_final" ] && [ ! -f "{partial_fails}" ]; then
                  # First in-flight salvage attempt fails -> must warn and retry on next poll without stopping training
                  echo "1" > "{partial_fails}"
                  exit 1
                fi
                st=$(printf '%s' "$cmd" | sed -n 's/.*partial_\\([0-9]\\+\\)\\.tar.*/\\1/p')
                tar -cf "{rem}/partial_${{st}}.tar" -C "{rem_out}/run/checkpoints/$st" pretrained_model -C "{rem_out}" dataset_fingerprint.json
                exit 0 ;;
              *"tar -cf /content/small_artifacts.tar"*)
                tar -cf "{rem}/small_artifacts.tar" --ignore-failed-read -C "{rem}" run.rc run.pid run_launch.out -C "{rem_out}" train_summary.json train_pi05.log pi05_setup_and_run.out 2>/dev/null || true
                exit 0 ;;
              *"tar -cf /content/checkpoints.tar"*)
                tar -cf "{rem}/checkpoints.tar" -C "{rem_out}/run" checkpoints -C "{rem_out}" dataset_fingerprint.json
                exit 0 ;;
              *"sha256sum"*"partial_"*)
                st=$(printf '%s' "$cmd" | sed -n 's/.*partial_\\([0-9]\\+\\)\\.tar.*/\\1/p')
                echo "SHA256=$(sha256sum "{rem}/partial_${{st}}.tar" | awk '{{print $1}}')"
                exit 0 ;;
              *"sha256sum"*"small_artifacts.tar"*)
                echo "SHA256=$(sha256sum "{rem}/small_artifacts.tar" | awk '{{print $1}}')"
                exit 0 ;;
              *"sha256sum"*"checkpoints.tar"*)
                echo "SHA256=$(sha256sum "{rem}/checkpoints.tar" | awk '{{print $1}}')"
                exit 0 ;;
              "cat /content/partial_"*)
                st=$(printf '%s' "$cmd" | sed -n 's/.*partial_\\([0-9]\\+\\)\\.tar.*/\\1/p')
                cat "{rem}/partial_${{st}}.tar"; exit 0 ;;
              "cat /content/small_artifacts.tar") cat "{rem}/small_artifacts.tar"; exit 0 ;;
              "cat /content/checkpoints.tar") cat "{rem}/checkpoints.tar"; exit 0 ;;
              *) exit 0 ;;
            esac
            ;;
        esac
    """))
    stub.chmod(0o755)

    pull = tmp_path / "pull"
    step_s = "6500" if scenario == "budget_stop_inflight_and_final" else "0"
    env = dict(
        os.environ,
        PI05_DECISIONS_FILE=str(dec),
        PI05_PY=sys.executable,
        PI05_LOCAL_DS=str(ds),
        PI05_LOCAL_TOK=str(tok),
        PI05_COLAB_BIN=str(stub),
        PI05_LOCAL_PULL=str(pull),
        WATCH_POLL_S="0",
        WATCH_STEP_S=step_s,
    )
    r = subprocess.run(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m1", "--run-tag", "r1",
         "--main-steps", "5500", "--save-freq", "1000", "--go", "--decision-ts", "2026-12-07 00:25"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r.returncode == expected_rc, r.stdout + r.stderr
    call_lines = calls.read_text().splitlines()
    assert any(c.startswith("stop -s pi05-elrobot-m1") for c in call_lines)

    if scenario == "rc0_layout_unchanged":
        assert (pull / "checkpoints" / "001000" / "pretrained_model" / "adapter_model.safetensors").is_file()
        assert (pull / "dataset_fingerprint.json").is_file()
        assert not list(pull.glob("PARTIAL_rc*.txt"))
    else:
        marker = pull / f"PARTIAL_rc{expected_rc}.txt"
        assert marker.is_file(), r.stderr
        m_txt = marker.read_text()
        assert f"rc={expected_rc}" in m_txt
        assert f"status={expect_status}" in m_txt
        assert any("kill -TERM" in c for c in call_lines), "must stop remote run.pid before final salvage"
        assert not (pull / "checkpoints").exists(), "partial salvage must stay outside checkpoints/"
        if expect_partial_step:
            assert f"step={expect_partial_step}" in m_txt
            assert (pull / "partial_checkpoints" / expect_partial_step / "pretrained_model" / "adapter_model.safetensors").is_file()
            assert (pull / "partial_checkpoints" / expect_partial_step / "dataset_fingerprint.json").is_file()
        if scenario == "budget_stop_inflight_and_final":
            assert "in-flight pull failed for step=001000" in r.stderr
            assert (pull / "partial_checkpoints" / "001000" / "pretrained_model" / "adapter_model.safetensors").is_file()
            assert "reserve=300s" in r.stderr


def test_smoke_paired_eval_missing_exits_94_and_summary_records_steps_cap(tmp_path):
    """Research 1 guard: smoke §7 exits rc=94 instead of silently skipping when paired_eval_pi05.py is missing,
    and train_summary.json records steps, save_freq, and cap_cu."""
    sh = COLAB / "pi05_lora_elrobot.sh"
    fake_m = tmp_path / "miniforge3"
    (fake_m / "bin").mkdir(parents=True)
    (fake_m / "envs" / "lerobot" / "bin").mkdir(parents=True)
    (fake_m / "bin" / "mamba").write_text("#!/usr/bin/env bash\nexit 0\n")
    (fake_m / "bin" / "mamba").chmod(0o755)
    py = fake_m / "envs" / "lerobot" / "bin" / "python"
    py.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi
        if [ "$1" = "-c" ] && [[ "$2" == *snapshot_download* ]]; then exit 0; fi
        exec "{sys.executable}" "$@"
    """))
    py.chmod(0o755)
    lt = fake_m / "envs" / "lerobot" / "bin" / "lerobot-train"
    lt.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, sys
        from pathlib import Path
        out_dir = Path([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--output_dir=")][0])
        pm = out_dir / "checkpoints" / "000150" / "pretrained_model"
        pm.mkdir(parents=True, exist_ok=True)
        (pm / "adapter_config.json").write_text(json.dumps({{"r": 16, "lora_alpha": 16}}))
        print("Loaded state dict from model.safetensors")
        print("step:10 loss:0.50 mem_gb:10.0")
    """))
    lt.chmod(0o755)
    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    out_dir = tmp_path / "out_missing_eval"
    r = subprocess.run(
        ["bash", str(sh), "--mode", "smoke", "--dataset-root", str(ds), "--output-dir", str(out_dir),
         "--steps", "150", "--save-freq", "150", "--cap-cu", "1.5"],
        capture_output=True, text=True,
        env=dict(
            os.environ,
            PI05_MINIFORGE_DIR=str(fake_m),
            HF_HUB_CACHE=str(tmp_path / "hf_cache"),
            PI05_PAIRED_EVAL_PY=str(tmp_path / "does_not_exist.py"),
        ),
        check=False,
    )
    assert r.returncode == 94, (out_dir / "pi05_setup_and_run.out").read_text() if (out_dir / "pi05_setup_and_run.out").exists() else r.stderr
    assert "PI05-DONE rc=94 paired_eval_missing" in (out_dir / "pi05_setup_and_run.out").read_text()
    summary = json.loads((out_dir / "train_summary.json").read_text())
    assert summary["steps"] == 150 and summary["save_freq"] == 150 and summary["cap_cu"] == 1.5


def test_chunked_upload_mid_disconnect_429_recovery_skip_and_single_chunk(tmp_path):
    """Verify 64 MiB chunked upload default in dry-run, skipping already-verified remote chunk,
    partial-recv rc=255 + repeated HTTP 429 recovery, remote assembly full-file sha256 match,
    and single-chunk tokenizer.tar path."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 00:50 본 학습 GO (코디네이터)\n")

    # Default dry-run advertises 64 MiB chunks and 15 30 60 60 s waits
    dry = subprocess.check_output(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m2", "--run-tag", "r2", "--dry-run"],
        text=True, env=dict(os.environ, PI05_DECISIONS_FILE=str(dec), PI05_PY=sys.executable),
    )
    assert "chunked(67108864 B)" in dry and "waits: 15 30 60 60 s" in dry

    ds = tmp_path / "ds_main"
    (ds / "dice_base" / "meta").mkdir(parents=True)
    (ds / "dice_base" / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "dice_base" / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    (ds / "dice_base" / "blob.bin").write_bytes(b"CHUNKED_PAYLOAD_DATA_" * 1400)  # ~29 KB -> 3 chunks at 12288 B
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}\n")  # 10 KB tar -> 1 chunk at 12288 B

    # Pre-compute exact dataset.tar chunk 001 so we can pre-seed it on remote to verify skip-already-verified
    ref_tar = tmp_path / "ref_dataset.tar"
    subprocess.run(["tar", "-chf", str(ref_tar), "-C", str(ds), "."], check=True)
    ref_bytes = ref_tar.read_bytes()
    chunk_sz = 12288
    assert len(ref_bytes) > 2 * chunk_sz
    expected_full_sha = hashlib.sha256(ref_bytes).hexdigest()

    rem = tmp_path / "remote_content"
    rem_out = rem / "train" / "pi05_mat_r2"
    rem_out.mkdir(parents=True)
    (rem / "dataset.tar.chunk.001").write_bytes(ref_bytes[:chunk_sz])
    (rem / "run.pid").write_text("1234\n")
    (rem / "run.rc").write_text("0\n")
    (rem / "run_launch.out").write_text("")
    (rem_out / "pi05_setup_and_run.out").write_text("ok\n")
    (rem_out / "train_pi05.log").write_text("ok\n")
    (rem_out / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')
    pm = rem_out / "run" / "checkpoints" / "001000" / "pretrained_model"
    pm.mkdir(parents=True)
    (pm / "adapter_model.safetensors").write_bytes(b"w")
    (pm / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')

    act = tmp_path / "active.flag"
    calls = tmp_path / "calls.log"
    c2_cnt = tmp_path / "c2_cnt.txt"
    stub = tmp_path / "fake_colab"
    stub.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{calls}"
        case "$1" in
          usage)
            if [ -f "{act}" ]; then
              echo "Usage rate: 2.73/hr"
              echo "Active assignments: 1"
            else
              echo "Usage rate: 0.00/hr"
              echo "Active assignments: 0"
            fi
            ;;
          sessions)
            [ -f "{act}" ] && echo "[pi05-elrobot-m2] m-s-chunkok | Hardware: L4 | Running"
            exit 0
            ;;
          new) touch "{act}"; exit 0 ;;
          stop) rm -f "{act}"; exit 0 ;;
          upload) exit 0 ;;
          ssh)
            shift 3
            [ "$1" = "--" ] && shift
            cmd="$*"
            case "$cmd" in
              *"for f in '/content/dataset.tar'.chunk."*)
                for f in "{rem}"/dataset.tar.chunk.[0-9][0-9][0-9]; do
                  [ -f "$f" ] && sha256sum "$f" | sed "s|{rem}|/content|g"
                done
                exit 0 ;;
              *"cat >"*"/content/dataset.tar.chunk.002"*)
                n=0; [ -f "{c2_cnt}" ] && n=$(cat "{c2_cnt}"); n=$((n + 1)); echo "$n" > "{c2_cnt}"
                tmp_in=$(mktemp)
                cat > "$tmp_in"
                if [ "$n" -eq 1 ]; then
                  head -c 64 "$tmp_in" > "{rem}/dataset.tar.chunk.002.stale"
                  rm -f "$tmp_in"
                  echo "Connection to colab-runtime closed by remote host." >&2
                  exit 255
                elif [ "$n" -eq 2 ] || [ "$n" -eq 3 ]; then
                  rm -f "$tmp_in"
                  echo "[colab] Already-active SSH session (HTTP 429): another colab ssh is connected." >&2
                  exit 255
                else
                  local_cmd="${{cmd//\\/content/{rem}}}"
                  bash -c "$local_cmd" < "$tmp_in"
                  rc=$?; rm -f "$tmp_in"; exit "$rc"
                fi ;;
              *"cat >"*"/content/"*)
                local_cmd="${{cmd//\\/content/{rem}}}"
                bash -c "$local_cmd"
                exit $? ;;
              *"cat '/content/dataset.tar'.chunk."*)
                inner="${{cmd#bash -lc }}"
                local_cmd="${{inner//\\/content/{rem}}}"
                bash -c "$local_cmd"
                exit $? ;;
              *"sha256sum -c manifest.sha256"*) exit 0 ;;
              *"RUNRC="*) echo "RUNRC=0"; exit 0 ;;
              *"tar -cf /content/small_artifacts.tar"*)
                tar -cf "{rem}/small_artifacts.tar" --ignore-failed-read -C "{rem}" run.rc run.pid run_launch.out -C "{rem_out}" train_summary.json train_pi05.log pi05_setup_and_run.out 2>/dev/null || true
                exit 0 ;;
              *"tar -cf /content/checkpoints.tar"*)
                tar -cf "{rem}/checkpoints.tar" -C "{rem_out}/run" checkpoints -C "{rem_out}" dataset_fingerprint.json
                exit 0 ;;
              *"sha256sum"*"small_artifacts.tar"*)
                echo "SHA256=$(sha256sum "{rem}/small_artifacts.tar" | awk '{{print $1}}')"; exit 0 ;;
              *"sha256sum"*"checkpoints.tar"*)
                echo "SHA256=$(sha256sum "{rem}/checkpoints.tar" | awk '{{print $1}}')"; exit 0 ;;
              "cat /content/small_artifacts.tar") cat "{rem}/small_artifacts.tar"; exit 0 ;;
              "cat /content/checkpoints.tar") cat "{rem}/checkpoints.tar"; exit 0 ;;
              *) exit 0 ;;
            esac
            ;;
        esac
    """))
    stub.chmod(0o755)

    pull = tmp_path / "pull"
    r = subprocess.run(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m2", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-07 00:50"],
        capture_output=True, text=True,
        env=dict(
            os.environ,
            PI05_DECISIONS_FILE=str(dec),
            PI05_PY=sys.executable,
            PI05_LOCAL_DS=str(ds),
            PI05_LOCAL_TOK=str(tok),
            PI05_COLAB_BIN=str(stub),
            PI05_LOCAL_PULL=str(pull),
            PI05_UPLOAD_CHUNK_BYTES=str(chunk_sz),
            PI05_UPLOAD_RETRY_WAITS="0 0 0 0",
            WATCH_POLL_S="0",
        ),
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert int(c2_cnt.read_text().strip()) == 4
    assert "chunk=1/4" in r.stderr and "skipped_verified" in r.stderr
    assert "http_429=1" in r.stderr
    assert "file=tokenizer.tar chunk=1/1" in r.stderr
    assert not any("dataset.tar.chunk.001.partial" in c for c in calls.read_text().splitlines())
    assert (rem / "dataset.tar").is_file()
    assert hashlib.sha256((rem / "dataset.tar").read_bytes()).hexdigest() == expected_full_sha
    assert (rem / "tokenizer.tar").is_file()


def test_chunked_upload_exhaust_5_attempts_and_wait_budget_clamp(tmp_path):
    """Verify (a) 5 failed attempts (255/429) preserve rc=255 with 0 train calls and clean runtime stop,
    and (b) retry wait exceeding remaining file budget stops immediately with rc=124."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 00:50 본 학습 GO (코디네이터)\n")
    ds = tmp_path / "ds_main"
    (ds / "dice_base" / "meta").mkdir(parents=True)
    (ds / "dice_base" / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "dice_base" / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    (ds / "dice_base" / "blob.bin").write_bytes(b"X" * 20000)
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}\n")

    def run_fail_case(tag: str, waits: str, upload_tmo: str):
        d = tmp_path / tag
        d.mkdir()
        act = d / "active.flag"
        calls = d / "calls.log"
        cnt = d / "cnt.txt"
        stub = d / "fake_colab"
        stub.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env bash
            echo "$*" >> "{calls}"
            case "$1" in
              usage)
                if [ -f "{act}" ]; then
                  echo "Usage rate: 2.73/hr"
                  echo "Active assignments: 1"
                else
                  echo "Usage rate: 0.00/hr"
                  echo "Active assignments: 0"
                fi
                ;;
              sessions)
                [ -f "{act}" ] && echo "[pi05-elrobot-mf] m-s-{tag} | Hardware: L4 | Running"
                exit 0
                ;;
              new) touch "{act}"; exit 0 ;;
              stop) rm -f "{act}"; exit 0 ;;
              upload) exit 0 ;;
              ssh)
                shift 3
                [ "$1" = "--" ] && shift
                cmd="$*"
                if [[ "$cmd" == *"cat >"*"/content/dataset.tar"* ]]; then
                  n=0; [ -f "{cnt}" ] && n=$(cat "{cnt}"); n=$((n + 1)); echo "$n" > "{cnt}"
                  cat >/dev/null
                  echo "[colab] Already-active SSH session (HTTP 429): retry." >&2
                  exit 255
                fi
                exit 0 ;;
            esac
        """))
        stub.chmod(0o755)
        r = subprocess.run(
            ["bash", str(launch_sh), "main", "pi05-elrobot-mf", "--run-tag", "r2", "--go", "--decision-ts", "2026-12-07 00:50"],
            capture_output=True, text=True,
            env=dict(
                os.environ,
                PI05_DECISIONS_FILE=str(dec),
                PI05_PY=sys.executable,
                PI05_LOCAL_DS=str(ds),
                PI05_LOCAL_TOK=str(tok),
                PI05_COLAB_BIN=str(stub),
                PI05_LOCAL_PULL=str(d / "pull"),
                PI05_UPLOAD_CHUNK_BYTES="12288",
                PI05_UPLOAD_RETRY_WAITS=waits,
                PI05_UPLOAD_TIMEOUT_S=upload_tmo,
            ),
            check=False,
        )
        return r, int(cnt.read_text().strip()), calls.read_text().splitlines()

    # (a) Exhaust all 5 attempts -> rc=255, 0 train calls, runtime stopped
    r_ex, n_ex, calls_ex = run_fail_case("exhaust5", "0 0 0 0", "1800")
    assert r_ex.returncode == 255, r_ex.stdout + r_ex.stderr
    assert n_ex == 5
    assert "attempt=5/5" in r_ex.stderr and "http_429=1" in r_ex.stderr
    assert not any("setsid nohup" in c for c in calls_ex)
    assert any(c.startswith("stop -s pi05-elrobot-mf") for c in calls_ex)

    # (b) Wait (15s) exceeds remaining file budget (5s) -> stop rc=124 after 1 attempt, 0 train calls
    r_cl, n_cl, calls_cl = run_fail_case("wait_clamp", "15 30 60 60", "5")
    assert r_cl.returncode == 124, r_cl.stdout + r_cl.stderr
    assert n_cl == 1
    assert "retry_skipped budget_exhausted" in r_cl.stderr
    assert not any("setsid nohup" in c for c in calls_cl)
    assert any(c.startswith("stop -s pi05-elrobot-mf") for c in calls_cl)


def _make_resume_ckpt_fixture(base_dir: Path, ds_dir: Path, *, step: int = 4000, steps: int = 5500,
                              decay: int = 5500, warmup: int = 500, lr: float = 2.5e-5,
                              batch_size: int = 8, r: int = 16, lora_alpha: int = 16, seed: int = 0,
                              bad_fp: bool = False) -> Path:
    ckpt = base_dir / f"{step:06d}"
    pm = ckpt / "pretrained_model"
    ts = ckpt / "training_state"
    pm.mkdir(parents=True, exist_ok=True)
    ts.mkdir(parents=True, exist_ok=True)
    (pm / "adapter_model.safetensors").write_bytes(b"adapter-weights")
    (pm / "adapter_config.json").write_text(json.dumps({"r": r, "lora_alpha": lora_alpha}))
    (pm / "train_config.json").write_text(json.dumps({
        "steps": steps,
        "batch_size": batch_size,
        "seed": seed,
        "peft": {"method_type": "LORA", "r": r, "lora_alpha": lora_alpha},
        "policy": {
            "type": "pi05",
            "use_peft": True,
            "optimizer_lr": lr,
            "scheduler_decay_steps": decay,
            "scheduler_warmup_steps": warmup,
        },
    }))
    (ts / "training_step.json").write_text(json.dumps({"step": step}))
    (ts / "optimizer_state.safetensors").write_bytes(b"optim-state")
    (ts / "scheduler_state.json").write_text(json.dumps({"last_epoch": step}))
    info_sha = hashlib.sha256((ds_dir / "meta" / "info.json").read_bytes()).hexdigest()
    js_sha = hashlib.sha256((ds_dir / "meta" / "elrobot_joint_state.json").read_bytes()).hexdigest()
    (ckpt / "dataset_fingerprint.json").write_text(json.dumps({
        "info_json_sha256": ("0" * 64) if bad_fp else info_sha,
        "joint_state_meta_sha256": js_sha,
    }))
    return ckpt


def test_resume_from_validation_fingerprint_hyperparams_and_dry_run(tmp_path):
    """Verify --resume-from dry-run, main-only gate, fingerprint mismatch refusal, hyperparameter mismatch
    refusals, and missing training_state refusal."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    ds = tmp_path / "ds_main"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    env = dict(os.environ, PI05_PY=sys.executable, PI05_LOCAL_DS=str(ds))

    good_ckpt = _make_resume_ckpt_fixture(tmp_path / "good", ds, step=4000, steps=5500, decay=5500)
    dry = subprocess.run(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m3", "--run-tag", "r3",
         "--main-steps", "5500", "--save-freq", "1000", "--resume-from", str(good_ckpt), "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert dry.returncode == 0, dry.stderr + dry.stdout
    assert f"resume_from={good_ckpt} resume_step=4000" in dry.stdout
    assert "--resume-from /content/resume_ckpt" in dry.stdout

    # Smoke mode refuses --resume-from
    r_sm = subprocess.run(
        ["bash", str(launch_sh), "smoke", "pi05-elrobot-s3", "--run-tag", "r3",
         "--resume-from", str(good_ckpt), "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_sm.returncode == 2

    # Fingerprint mismatch -> rc=2
    bad_fp = _make_resume_ckpt_fixture(tmp_path / "bad_fp", ds, bad_fp=True)
    r_fp = subprocess.run(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m3", "--run-tag", "r3",
         "--main-steps", "5500", "--resume-from", str(bad_fp), "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_fp.returncode == 2 and "fingerprint mismatch" in r_fp.stderr

    # Hyperparameter mismatches -> rc=2
    for tag, kw in (
        ("bad_steps", {"steps": 10000, "decay": 10000}),
        ("bad_lr", {"lr": 1e-4}),
        ("bad_alpha", {"lora_alpha": 8}),
        ("bad_seed", {"seed": 7}),
        ("bad_bs", {"batch_size": 4}),
    ):
        ck = _make_resume_ckpt_fixture(tmp_path / tag, ds, **kw)
        r_hp = subprocess.run(
            ["bash", str(launch_sh), "main", "pi05-elrobot-m3", "--run-tag", "r3",
             "--main-steps", "5500", "--resume-from", str(ck), "--dry-run"],
            capture_output=True, text=True, env=env, check=False,
        )
        assert r_hp.returncode == 2 and "hyperparameter mismatch" in r_hp.stderr, (tag, r_hp.returncode, r_hp.stderr)

    # Missing optimizer_state.safetensors -> rc=2
    no_opt = _make_resume_ckpt_fixture(tmp_path / "no_opt", ds)
    (no_opt / "training_state" / "optimizer_state.safetensors").unlink()
    r_no = subprocess.run(
        ["bash", str(launch_sh), "main", "pi05-elrobot-m3", "--run-tag", "r3",
         "--main-steps", "5500", "--resume-from", str(no_opt), "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_no.returncode == 2 and "optimizer_state.safetensors" in r_no.stderr


def test_pi05_lora_elrobot_k_format_summary_and_resume_step_check(tmp_path):
    """Verify (c) format_big_number (1K..6K) step parsing in train_summary.json and
    resume first-logged-step > resume_step check."""
    sh = COLAB / "pi05_lora_elrobot.sh"
    ds = tmp_path / "ds"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')

    fake_m = tmp_path / "miniforge3"
    (fake_m / "bin").mkdir(parents=True)
    (fake_m / "envs" / "lerobot" / "bin").mkdir(parents=True)
    (fake_m / "bin" / "mamba").write_text("#!/usr/bin/env bash\nexit 0\n")
    (fake_m / "bin" / "mamba").chmod(0o755)
    py = fake_m / "envs" / "lerobot" / "bin" / "python"
    py.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        if [ "$1" = "-m" ] && [ "$2" = "pip" ]; then exit 0; fi
        if [ "$1" = "-c" ] && [[ "$2" == *snapshot_download* ]]; then exit 0; fi
        exec "{sys.executable}" "$@"
    """))
    py.chmod(0o755)

    lt_args = tmp_path / "lt_args.txt"
    lt = fake_m / "envs" / "lerobot" / "bin" / "lerobot-train"
    lt.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import json, os, sys
        from pathlib import Path
        Path({str(lt_args)!r}).write_text(" ".join(sys.argv[1:]) + "\\n")
        out_dir = Path([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--output_dir=")][0])
        pm = out_dir / "checkpoints" / "005500" / "pretrained_model"
        pm.mkdir(parents=True, exist_ok=True)
        (pm / "adapter_config.json").write_text(json.dumps({{"r": 16, "lora_alpha": 16}}))
        print("Loaded state dict from model.safetensors")
        mode = os.environ.get("STUB_STEP_MODE", "fresh_k")
        if mode == "fresh_k":
            # 22 lines: steps 50..950 then 1K (1000..1450? format_big_number(1000)='1K', 1050='1K', 1100='1K')
            for s in range(50, 1150, 50):
                tok = f"{{s}}" if s < 1000 else f"{{s/1000:.0f}}K"
                print(f"INFO step:{{tok}} loss:{{0.5 - s*1e-4:.3f}} mem_gb:10.5")
        elif mode == "resume_ok":
            for s in (4050, 4100, 4150):
                print(f"INFO step:{{s/1000:.0f}}K loss:0.200 mem_gb:10.5")
        elif mode == "resume_not_advanced":
            print("INFO step:50 loss:0.500 mem_gb:10.5")
    """))
    lt.chmod(0o755)
    base_env = dict(os.environ, PI05_MINIFORGE_DIR=str(fake_m), HF_HUB_CACHE=str(tmp_path / "hf_cache"))

    # (1) Fresh main run with 1K formatting -> all 22 lines parsed, step 50..1100, 0 mismatches
    out1 = tmp_path / "out_k"
    r1 = subprocess.run(
        ["bash", str(sh), "--mode", "main", "--dataset-root", str(ds), "--output-dir", str(out1),
         "--steps", "5500", "--decay-steps", "5500", "--save-freq", "1000", "--log-freq", "50"],
        capture_output=True, text=True, env=dict(base_env, STUB_STEP_MODE="fresh_k"), check=False,
    )
    assert r1.returncode == 0, (out1 / "pi05_setup_and_run.out").read_text()
    s1 = json.loads((out1 / "train_summary.json").read_text())
    assert s1["n_logged_steps"] == 22
    assert s1["first_logged_step"] == 50 and s1["last_logged_step"] == 1100
    assert s1["step_format_mismatches"] == 0

    # (2) Resumed run from step 4000 -> passes --resume=true, first_logged_step == 4050
    res_ckpt = _make_resume_ckpt_fixture(tmp_path / "res", ds, step=4000, steps=5500, decay=5500)
    out2 = tmp_path / "out_res_ok"
    r2 = subprocess.run(
        ["bash", str(sh), "--mode", "main", "--dataset-root", str(ds), "--output-dir", str(out2),
         "--steps", "5500", "--decay-steps", "5500", "--save-freq", "1000", "--log-freq", "50",
         "--resume-from", str(res_ckpt)],
        capture_output=True, text=True, env=dict(base_env, STUB_STEP_MODE="resume_ok"), check=False,
    )
    assert r2.returncode == 0, (out2 / "pi05_setup_and_run.out").read_text()
    assert "--resume=true" in lt_args.read_text()
    s2 = json.loads((out2 / "train_summary.json").read_text())
    assert s2["resumed_from_step"] == 4000 and s2["first_logged_step"] == 4050

    # (3) Resumed run whose first logged step is 50 (<= 4000) -> fails rc=93
    out3 = tmp_path / "out_res_bad"
    r3 = subprocess.run(
        ["bash", str(sh), "--mode", "main", "--dataset-root", str(ds), "--output-dir", str(out3),
         "--steps", "5500", "--decay-steps", "5500", "--save-freq", "1000", "--log-freq", "50",
         "--resume-from", str(res_ckpt)],
        capture_output=True, text=True, env=dict(base_env, STUB_STEP_MODE="resume_not_advanced"), check=False,
    )
    assert r3.returncode == 93


def test_launch_cmd_429_only_retry_training_state_salvage_and_poll_stderr_redaction(tmp_path):
    """Verify (b) LAUNCH_CMD retries ONLY on explicit HTTP 429 (not plain rc=255),
    (d)/(e) salvage packs training_state + redacted train_log_steps.txt,
    (f) poll SSH failure logs redacted stderr, and (a) per-attempt assemble tmp name."""
    launch_sh = COLAB / "launch_pi05_colab.sh"
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 05:30 본 학습 GO (코디네이터)\n")
    ds = tmp_path / "ds_main"
    (ds / "meta").mkdir(parents=True)
    (ds / "meta" / "info.json").write_text('{"fps": 10}\n')
    (ds / "meta" / "elrobot_joint_state.json").write_text('{"dof": 6}\n')
    tok = tmp_path / "tok"
    tok.mkdir()
    (tok / "tokenizer.json").write_text("{}\n")

    def run_case(tag: str, launch_err_mode: str):
        d = tmp_path / tag
        d.mkdir()
        rem = d / "remote_content"
        rem_out = rem / "train" / "pi05_mat_r3"
        rem_out.mkdir(parents=True)
        (rem / "run.pid").write_text("1234\n")
        (rem / "run.rc").write_text("2\n")
        (rem / "run_launch.out").write_text("")
        (rem_out / "pi05_setup_and_run.out").write_text("ok\n")
        (rem_out / "train_pi05.log").write_text("INFO step:1K loss:0.25 Bearer SECRET_TOK_123\n")
        (rem_out / "dataset_fingerprint.json").write_text('{"info_json_sha256": "abc"}\n')
        pm = rem_out / "run" / "checkpoints" / "001000" / "pretrained_model"
        ts = rem_out / "run" / "checkpoints" / "001000" / "training_state"
        pm.mkdir(parents=True)
        ts.mkdir(parents=True)
        (pm / "adapter_model.safetensors").write_bytes(b"w")
        (ts / "optimizer_state.safetensors").write_bytes(b"opt")
        (ts / "training_step.json").write_text('{"step": 1000}\n')

        act = d / "active.flag"
        lcnt = d / "launch_cnt.txt"
        pcnt = d / "poll_cnt.txt"
        stub = d / "fake_colab"
        stub.write_text(textwrap.dedent(f"""\
            #!/usr/bin/env bash
            case "$1" in
              usage)
                if [ -f "{act}" ]; then
                  echo "Usage rate: 2.73/hr"
                  echo "Active assignments: 1"
                else
                  echo "Usage rate: 0.00/hr"
                  echo "Active assignments: 0"
                fi ;;
              sessions)
                [ -f "{act}" ] && echo "[pi05-elrobot-mr] m-s-{tag} | Hardware: L4 | Running"
                exit 0 ;;
              new) touch "{act}"; exit 0 ;;
              stop) rm -f "{act}"; exit 0 ;;
              upload) exit 0 ;;
              ssh)
                shift 3
                [ "$1" = "--" ] && shift
                cmd="$*"
                case "$cmd" in
                  *"cat >"*"/content/"*)
                    local_cmd="${{cmd//\\/content/{rem}}}"
                    bash -c "$local_cmd"; exit $? ;;
                  *"sha256sum -c manifest.sha256"*) exit 0 ;;
                  *"setsid nohup"*)
                    n=0; [ -f "{lcnt}" ] && n=$(cat "{lcnt}"); n=$((n + 1)); echo "$n" > "{lcnt}"
                    if [ "$n" -eq 1 ]; then
                      if [ "{launch_err_mode}" = "429_then_ok" ]; then
                        echo "[colab] Already-active SSH session (HTTP 429)" >&2
                        exit 255
                      else
                        echo "Connection to colab-runtime closed by remote host." >&2
                        exit 255
                      fi
                    fi
                    exit 0 ;;
                  *"RUNRC="*)
                    n=0; [ -f "{pcnt}" ] && n=$(cat "{pcnt}"); n=$((n + 1)); echo "$n" > "{pcnt}"
                    if [ "$n" -eq 1 ]; then
                      echo "ssh transient error Bearer TOPSECRET_TOKEN_XYZ" >&2
                      exit 255
                    fi
                    echo "RUNRC=2"; exit 0 ;;
                  *"readlink"*"checkpoints/last"*) echo "001000"; exit 0 ;;
                  *"tar -cf"*"/content/partial_"*)
                    # Enforce that training_state IS included in the real remote tar command
                    [[ "$cmd" == *"pretrained_model training_state"* ]] || exit 89
                    tar -cf "{rem}/partial_001000.tar" -C "{rem_out}/run/checkpoints/001000" pretrained_model training_state -C "{rem_out}" dataset_fingerprint.json
                    exit 0 ;;
                  *"grep -E 'step:'"*)
                    cat "{rem_out}/train_pi05.log"; exit 0 ;;
                  *"tar -cf /content/small_artifacts.tar"*)
                    tar -cf "{rem}/small_artifacts.tar" --ignore-failed-read -C "{rem}" run.rc run.pid run_launch.out -C "{rem_out}" train_pi05.log 2>/dev/null || true
                    exit 0 ;;
                  *"sha256sum"*"partial_001000.tar"*)
                    echo "SHA256=$(sha256sum "{rem}/partial_001000.tar" | awk '{{print $1}}')"; exit 0 ;;
                  *"sha256sum"*"small_artifacts.tar"*)
                    echo "SHA256=$(sha256sum "{rem}/small_artifacts.tar" | awk '{{print $1}}')"; exit 0 ;;
                  "cat /content/partial_001000.tar") cat "{rem}/partial_001000.tar"; exit 0 ;;
                  "cat /content/small_artifacts.tar") cat "{rem}/small_artifacts.tar"; exit 0 ;;
                  *) exit 0 ;;
                esac ;;
            esac
        """))
        stub.chmod(0o755)
        pull = d / "pull"
        r = subprocess.run(
            ["bash", str(launch_sh), "main", "pi05-elrobot-mr", "--run-tag", "r3", "--go", "--decision-ts", "2026-12-07 05:30"],
            capture_output=True, text=True,
            env=dict(
                os.environ,
                PI05_DECISIONS_FILE=str(dec),
                PI05_PY=sys.executable,
                PI05_LOCAL_DS=str(ds),
                PI05_LOCAL_TOK=str(tok),
                PI05_COLAB_BIN=str(stub),
                PI05_LOCAL_PULL=str(pull),
                PI05_UPLOAD_RETRY_WAITS="0 0 0 0",
                WATCH_POLL_S="0",
            ),
            check=False,
        )
        return r, int(lcnt.read_text().strip()), pull

    # (1) HTTP 429 on LAUNCH_CMD -> retries and succeeds; poll fail logs redacted stderr; salvage includes training_state + train_log_steps.txt
    r1, n1, pull1 = run_case("launch_429", "429_then_ok")
    assert r1.returncode == 2, r1.stdout + r1.stderr
    assert n1 == 2
    assert "[poll]" in r1.stderr and "ssh_fail streak=1 rc=255" in r1.stderr
    assert "TOPSECRET_TOKEN_XYZ" not in r1.stderr and "[REDACTED]" in r1.stderr
    assert (pull1 / "partial_checkpoints" / "001000" / "training_state" / "optimizer_state.safetensors").is_file()
    log_steps = (pull1 / "partial_checkpoints" / "001000" / "train_log_steps.txt").read_text()
    assert "step:1K" in log_steps and "SECRET_TOK_123" not in log_steps and "[REDACTED]" in log_steps

    # (2) Plain rc=255 (no HTTP 429) on LAUNCH_CMD -> NO retry (attempt count == 1, rc=255)
    r2, n2, _ = run_case("launch_255_no429", "plain_255")
    assert r2.returncode == 255, r2.stdout + r2.stderr
    assert n2 == 1
