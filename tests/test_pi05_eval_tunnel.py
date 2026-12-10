# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""Focused CPU mock regression tests for Colab π0.5 eval policy_server + loopback SSH tunnel."""
from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
COLAB = REPO / "scripts" / "cutting" / "policy" / "colab"
LAUNCH_SH = COLAB / "launch_pi05_eval_tunnel.sh"
SMOKE_PY = COLAB / "eval_tunnel_smoke.py"
BASE_REV = "22c30e5b34f9e7ab738b1b34fc2fc5ecfe2d28f0"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _make_ckpt_fixture(base_dir: Path, *, dtype: str = "bfloat16", flow_steps: int = 10) -> tuple[Path, str]:
    ckpt = base_dir / "004000" / "pretrained_model"
    ckpt.mkdir(parents=True, exist_ok=True)
    aw = ckpt / "adapter_model.safetensors"
    aw.write_bytes(b"FAKE_004000_ADAPTER_WEIGHTS")
    sha = hashlib.sha256(aw.read_bytes()).hexdigest()
    (ckpt / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 16}))
    (ckpt / "config.json").write_text(json.dumps({
        "type": "pi05",
        "use_peft": True,
        "dtype": dtype,
        "num_inference_steps": flow_steps,
        "pretrained_revision": BASE_REV,
        "input_features": {
            "observation.state": {"type": "STATE", "shape": [7]},
            "observation.images.top": {"type": "VISUAL", "shape": [3, 224, 304]},
            "observation.images.wrist": {"type": "VISUAL", "shape": [3, 224, 224]},
        },
    }))
    (ckpt / "train_config.json").write_text(json.dumps({"steps": 5500}))
    (ckpt / "policy_preprocessor.json").write_text("{}\n")
    (ckpt / "policy_postprocessor.json").write_text("{}\n")
    return ckpt, sha


def test_eval_tunnel_syntax_dry_run_and_guards(tmp_path):
    assert subprocess.run(["bash", "-n", str(LAUNCH_SH)], check=False).returncode == 0
    assert subprocess.run([sys.executable, "-m", "py_compile", str(SMOKE_PY)], check=False).returncode == 0

    ckpt, sha = _make_ckpt_fixture(tmp_path / "good")
    port = _free_port()
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 14:30 Colab 평가 터널 GO (코디네이터)\n")
    env = dict(os.environ, PI05_PY=sys.executable, PI05_DECISIONS_FILE=str(dec))

    # 1) --dry-run advertises single ProxyCommand SSH tunnel on loopback + adapter sha256 + base rev + r5 compat
    r_dry = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-004000-r1", "--run-tag", "r1", "--ckpt", str(ckpt),
         "--local-port", str(port), "--expect-adapter-sha256", sha, "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_dry.returncode == 0, r_dry.stderr + r_dry.stdout
    assert f"local_port=127.0.0.1:{port}" in r_dry.stdout
    assert f"-L 127.0.0.1:{port}:127.0.0.1:6000" in r_dry.stdout
    assert " -C -o " in r_dry.stdout and "-T root@colab-runtime" in r_dry.stdout
    assert "ProxyCommand=" in r_dry.stdout and "ssh --proxy-mode -s pi05-eval-004000-r1" in r_dry.stdout
    assert f"adapter_sha256={sha}" in r_dry.stdout and f"base_rev={BASE_REV}" in r_dry.stdout
    assert "tokenizer.tar" in r_dry.stdout and "EVAL_TOKENIZER_OK=google/paligemma-3b-pt-224" in r_dry.stdout
    assert "run_eval_r8.sh" in r_dry.stdout and f"--remote-port {port}" in r_dry.stdout
    assert "smoke_real_frames_npz=" in r_dry.stdout

    # 1b) Missing local tokenizer cache refused at 0 CU (rc=2)
    r_notok = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-004000-r1", "--run-tag", "r1", "--ckpt", str(ckpt),
         "--local-port", str(port), "--dry-run"],
        capture_output=True, text=True,
        env=dict(env, PI05_LOCAL_TOK=str(tmp_path / "missing_tok")), check=False,
    )
    assert r_notok.returncode == 2 and "tokenizer cache" in r_notok.stderr

    # 2) Training runtime prefix refused (rc=2)
    r_pref = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-elrobot-main-r3", "--run-tag", "r1", "--ckpt", str(ckpt),
         "--local-port", str(port), "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_pref.returncode == 2 and "pi05-eval-" in r_pref.stderr

    # 3) Adapter sha256 mismatch refused (rc=2)
    r_sha = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-004000-r1", "--run-tag", "r1", "--ckpt", str(ckpt),
         "--local-port", str(port), "--expect-adapter-sha256", "0" * 64, "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_sha.returncode == 2 and "sha256" in r_sha.stderr

    # 4) Wrong dtype refused (rc=2)
    bad_ckpt, _ = _make_ckpt_fixture(tmp_path / "bad_dtype", dtype="float32")
    r_dt = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-004000-r1", "--run-tag", "r1", "--ckpt", str(bad_ckpt),
         "--local-port", str(port), "--dry-run"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_dt.returncode == 2 and "bfloat16" in r_dt.stderr

    # 5) Missing GO heading refused (rc=2)
    r_nogo = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-004000-r1", "--run-tag", "r1", "--ckpt", str(ckpt),
         "--local-port", str(port), "--smoke-only", "--go", "--decision-ts", "2026-12-07 14:31"],
        capture_output=True, text=True, env=env, check=False,
    )
    assert r_nogo.returncode == 2


def test_eval_tunnel_412_refusal_does_not_touch_training_runtime(tmp_path):
    """When Colab refuses concurrent allocation (HTTP 412), exit explicitly without stopping any other runtime."""
    ckpt, sha = _make_ckpt_fixture(tmp_path / "ckpt")
    port = _free_port()
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 14:30 Colab 평가 터널 GO (코디네이터)\n")
    calls = tmp_path / "calls.log"
    stub_colab = tmp_path / "fake_colab"
    stub_colab.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{calls}"
        case "$1" in
          sessions) echo "[pi05-elrobot-main-r3] m-s-train-r3 | Hardware: L4 | Running"; exit 0 ;;
          usage) echo "Current balance: 390.00 compute units"; echo "Usage rate: 2.73/hr"; echo "Active assignments: 1"; exit 0 ;;
          new) echo "[colab] Allocation refused (precondition failed)." >&2; exit 1 ;;
          stop) exit 0 ;;
        esac
    """))
    stub_colab.chmod(0o755)
    r = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-004000-r1", "--run-tag", "r1", "--ckpt", str(ckpt),
         "--local-port", str(port), "--expect-adapter-sha256", sha, "--smoke-only",
         "--go", "--decision-ts", "2026-12-07 14:30", "--out-dir", str(tmp_path / "out_412")],
        capture_output=True, text=True,
        env=dict(os.environ, PI05_PY=sys.executable, PI05_DECISIONS_FILE=str(dec), PI05_COLAB_BIN=str(stub_colab)),
        check=False,
    )
    assert r.returncode == 1
    assert not any(c.startswith("stop ") for c in calls.read_text().splitlines())


@pytest.mark.parametrize(
    "mode,expected_rc",
    [
        ("ok", 0),
        ("drop_mid_smoke", 1),
        ("bad_adapter_sha_marker", 12),
        ("missing_eval_meta_marker", 12),
        ("missing_task_marker", 12),
        ("missing_tokenizer_marker", 12),
    ],
)
def test_eval_tunnel_smoke_end_to_end_and_failure_modes(tmp_path, mode, expected_rc):
    """End-to-end mock over real local loopback TCP multiprocessing.connection Listener:
    verifies readiness provenance, secret redaction, 1+5+19=25 finite [7] actions, no fallback on drop,
    and clean 5-condition runtime teardown."""
    ckpt, sha = _make_ckpt_fixture(tmp_path / "ckpt")
    port = _free_port()
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 14:30 Colab 평가 터널 GO (코디네이터)\n")
    act = tmp_path / "active.flag"
    calls = tmp_path / "colab_calls.log"
    stub_colab = tmp_path / "fake_colab"
    stub_colab.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$*" >> "{calls}"
        case "$1" in
          sessions)
            echo "[pi05-elrobot-main-r3] m-s-train-r3 | Hardware: L4 | Running"
            [ -f "{act}" ] && echo "[pi05-eval-004000-r1] m-s-eval-r1 | Hardware: L4 | Running"
            exit 0 ;;
          usage)
            if [ -f "{act}" ]; then
              echo "Current balance: 390.00 compute units"
              echo "Usage rate: 5.46/hr"
              echo "Active assignments: 2"
            else
              echo "Current balance: 389.90 compute units"
              echo "Usage rate: 2.73/hr"
              echo "Active assignments: 1"
            fi ;;
          new) touch "{act}"; exit 0 ;;
          stop) [ "$2" = "-s" ] && [ "$3" = "pi05-eval-004000-r1" ] && rm -f "{act}"; exit 0 ;;
          upload) exit 0 ;;
          ssh) cat >/dev/null; exit 0 ;;
        esac
    """))
    stub_colab.chmod(0o755)

    # Stub ssh launches a real loopback multiprocessing.connection mock policy server on 127.0.0.1:<port>
    mock_srv_py = tmp_path / "mock_srv.py"
    rep_sha = ("0" * 64) if mode == "bad_adapter_sha_marker" else sha
    meta_line = "" if mode == "missing_eval_meta_marker" else "EVAL_META dtype=bfloat16 num_inference_steps=10 n_action_steps=20 Bearer SECRET_TOK_99"
    tok_line = "" if mode == "missing_tokenizer_marker" else "EVAL_TOKENIZER_OK=google/paligemma-3b-pt-224 GemmaTokenizer 257152"
    task_part = "task: 'wrong task'" if mode == "missing_task_marker" else "task: 'dice the tofu on the board into a grid of cubes'"
    mock_srv_py.write_text(textwrap.dedent(f"""\
        import sys, numpy as np
        from multiprocessing.connection import Listener
        sys.path.insert(0, {str(REPO / "scripts" / "cutting" / "policy")!r})
        from policy_wire import pack

        print("EVAL_ADAPTER_SHA256={rep_sha}", flush=True)
        print("EVAL_BASE_REV={BASE_REV}", flush=True)
        if {meta_line!r}:
            print({meta_line!r}, flush=True)
        else:
            print("Bearer SECRET_TOK_99", flush=True)
        if {tok_line!r}:
            print({tok_line!r}, flush=True)
        print("✓ Loaded state dict from model.safetensors", flush=True)
        print("type pi05 chunk_size 50 n_action_steps 20 temporal_ensemble None", flush=True)
        print("inputs: ['observation.images.top', 'observation.images.wrist', 'observation.state'] cameras: ['top', 'wrist'] {task_part}", flush=True)
        with Listener(("127.0.0.1", {port}), authkey=b"tofu") as listener:
            print("ready", flush=True)
            conn = listener.accept()
            n_act = 0
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                if msg["cmd"] == "reset":
                    conn.send("ok")
                elif msg["cmd"] == "act":
                    n_act += 1
                    if {mode!r} == "drop_mid_smoke" and n_act >= 3:
                        conn.close()
                        break
                    conn.send(pack(np.linspace(-0.2, 0.2, 7, dtype=np.float32)))
    """))
    stub_ssh = tmp_path / "fake_ssh"
    stub_ssh.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        found_host=0
        for a in "$@"; do
          [ "$a" = "root@colab-runtime" ] && found_host=1
        done
        if [ "$found_host" -ne 1 ]; then
          echo "fake_ssh: missing required root@colab-runtime host arg (got: $*)" >&2
          exit 255
        fi
        exec "{sys.executable}" "{mock_srv_py}"
    """))
    stub_ssh.chmod(0o755)

    out_dir = tmp_path / f"out_{mode}"
    r = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-004000-r1", "--run-tag", "r1", "--ckpt", str(ckpt),
         "--local-port", str(port), "--expect-adapter-sha256", sha, "--smoke-only",
         "--go", "--decision-ts", "2026-12-07 14:30", "--out-dir", str(out_dir)],
        capture_output=True, text=True,
        env=dict(
            os.environ,
            PI05_PY=sys.executable,
            PI05_DECISIONS_FILE=str(dec),
            PI05_COLAB_BIN=str(stub_colab),
            PI05_SSH_BIN=str(stub_ssh),
        ),
        check=False,
    )
    assert r.returncode == expected_rc, r.stdout + r.stderr
    c_lines = calls.read_text().splitlines()
    assert any(c == "stop -s pi05-eval-004000-r1" for c in c_lines)
    assert not any("pi05-elrobot-main-r3" in c and c.startswith("stop ") for c in c_lines)
    assert (out_dir / "cu_summary.txt").is_file()
    srv_txt = (out_dir / "tunnel_server.log").read_text()
    assert "SECRET_TOK_99" not in srv_txt and "[REDACTED]" in srv_txt

    if mode == "ok":
        ready = json.loads((out_dir / "ready.json").read_text())
        assert ready["adapter_sha256"] == sha and ready["base_rev"] == BASE_REV and ready["dtype"] == "bfloat16"
        sm = json.loads((out_dir / "tunnel_smoke.json").read_text())
        assert sm["total_actions_checked"] == 25 and sm["all_actions_finite"] is True
        assert sm["output_shape"] == [7] and sm["eval_est_hours_formula_4p2_plus_1200x"] >= 4.2
    elif mode in ("bad_adapter_sha_marker", "missing_eval_meta_marker", "missing_task_marker", "missing_tokenizer_marker"):
        assert (out_dir / "TUNNEL_FAILED").is_file()
        assert not (out_dir / "tunnel_smoke.json").exists()
    elif mode == "drop_mid_smoke":
        assert not (out_dir / "tunnel_smoke.json").exists()


def test_eval_tunnel_tokenizer_cache_transfer_empty_remote_cache(tmp_path):
    """Empty remote HF_HUB_CACHE CPU regression: verifies tokenizer.tar is staged in manifest.sha256,
    uploaded via verified chunked SSH stream, unpacked into empty remote HF_HUB_CACHE, and loaded
    offline by real AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224', local_files_only=True).
    Fails on parent 25246de where tokenizer.tar is not transferred."""
    real_tok = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/hf_cache/models--google--paligemma-3b-pt-224'))
    lpy = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/research3_tofu_policy/envs/lerobot/bin/python'))
    if not (real_tok.is_dir() and lpy.is_file()):
        pytest.skip("local paligemma tokenizer cache or lerobot env not present")

    ckpt, sha = _make_ckpt_fixture(tmp_path / "ckpt")
    port = _free_port()
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 16:40 Colab 평가 터널 r3 GO (코디네이터)\n")
    rem = tmp_path / "remote_content"
    rem.mkdir()
    act = tmp_path / "active.flag"

    # Stub colab copies uploaded small files and executes real remote_cmd for chunked tokenizer.tar stream
    stub_colab = tmp_path / "fake_colab"
    stub_colab.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        case "$1" in
          sessions) [ -f "{act}" ] && echo "[pi05-eval-tok-r3] m-s-tok | Hardware: L4 | Running"; exit 0 ;;
          usage)
            if [ -f "{act}" ]; then
              echo "Current balance: 390.00 compute units"; echo "Usage rate: 2.73/hr"; echo "Active assignments: 1"
            else
              echo "Current balance: 389.99 compute units"; echo "Usage rate: 0.00/hr"; echo "Active assignments: 0"
            fi ;;
          new) touch "{act}"; exit 0 ;;
          stop) rm -f "{act}"; exit 0 ;;
          upload)
            # upload -s RUNTIME LOCAL REMOTE
            dst="${{5#/content/}}"
            cp "$4" "{rem}/$dst"
            exit 0 ;;
          ssh)
            shift 3
            [ "$1" = "--" ] && shift
            cmd="$*"
            if [[ "$cmd" == "bash -lc "* ]]; then
              inner="${{cmd#bash -lc }}"
              bash -c "${{inner//\\/content/{rem}}}"
            else
              bash -c "${{cmd//\\/content/{rem}}}"
            fi
            exit $? ;;
        esac
    """))
    stub_colab.chmod(0o755)

    # Stub ssh verifies manifest.sha256, unpacks tokenizer.tar into an EMPTY remote hf_cache,
    # runs REAL offline AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224', local_files_only=True),
    # and serves a loopback mock listener.
    tok_srv_py = tmp_path / "tok_srv.py"
    tok_srv_py.write_text(textwrap.dedent(f"""\
        import os, subprocess, sys, numpy as np
        from multiprocessing.connection import Listener
        from pathlib import Path

        rem = Path({str(rem)!r})
        subprocess.run(["sha256sum", "-c", "manifest.sha256"], cwd=rem, check=True)
        tok_tar = rem / "tokenizer.tar"
        if not tok_tar.is_file():
            raise SystemExit("missing /content/tokenizer.tar on remote (parent 25246de bug)")
        hf_cache = rem / "hf_cache"
        tok_dst = hf_cache / "models--google--paligemma-3b-pt-224"
        tok_dst.mkdir(parents=True, exist_ok=True)
        subprocess.run(["tar", "-xf", str(tok_tar), "-C", str(tok_dst)], check=True)

        # Real offline AutoTokenizer verification against the newly unpacked empty cache
        env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_CACHE=str(hf_cache), CUDA_VISIBLE_DEVICES="")
        out = subprocess.check_output(
            [{str(lpy)!r}, "-c",
             "from transformers import AutoTokenizer; tok = AutoTokenizer.from_pretrained('google/paligemma-3b-pt-224', local_files_only=True); assert tok.vocab_size > 0; print('EVAL_TOKENIZER_OK=google/paligemma-3b-pt-224', type(tok).__name__, tok.vocab_size)"],
            env=env, text=True,
        ).strip()
        print("EVAL_ADAPTER_SHA256={sha}", flush=True)
        print("EVAL_BASE_REV={BASE_REV}", flush=True)
        print("EVAL_META dtype=bfloat16 num_inference_steps=10 n_action_steps=20", flush=True)
        print(out, flush=True)
        print("✓ Loaded state dict from model.safetensors", flush=True)
        print("type pi05 chunk_size 50 n_action_steps 20 temporal_ensemble None", flush=True)
        print("inputs: ['observation.images.top', 'observation.images.wrist', 'observation.state'] cameras: ['top', 'wrist'] task: 'dice the tofu on the board into a grid of cubes'", flush=True)

        sys.path.insert(0, {str(REPO / "scripts" / "cutting" / "policy")!r})
        from policy_wire import pack
        with Listener(("127.0.0.1", {port}), authkey=b"tofu") as listener:
            print("ready", flush=True)
            conn = listener.accept()
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                if msg["cmd"] == "reset":
                    conn.send("ok")
                elif msg["cmd"] == "act":
                    conn.send(pack(np.zeros(7, dtype=np.float32)))
    """))
    stub_ssh = tmp_path / "fake_ssh"
    stub_ssh.write_text(f"#!/usr/bin/env bash\nexec \"{sys.executable}\" \"{tok_srv_py}\"\n")
    stub_ssh.chmod(0o755)

    out_dir = tmp_path / "out_tok"
    # Use 8 MiB chunk size so 21 MiB tokenizer.tar exercises the multi-chunk + assemble path too
    r = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-tok-r3", "--run-tag", "r3", "--ckpt", str(ckpt),
         "--local-port", str(port), "--expect-adapter-sha256", sha, "--smoke-only",
         "--go", "--decision-ts", "2026-12-07 16:40", "--out-dir", str(out_dir)],
        capture_output=True, text=True,
        env=dict(
            os.environ,
            PI05_PY=sys.executable,
            PI05_DECISIONS_FILE=str(dec),
            PI05_COLAB_BIN=str(stub_colab),
            PI05_SSH_BIN=str(stub_ssh),
            PI05_LOCAL_TOK=str(real_tok),
            PI05_UPLOAD_CHUNK_BYTES="8388608",
            PI05_UPLOAD_RETRY_WAITS="0 0 0 0",
        ),
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "EVAL_TOKENIZER_OK=google/paligemma-3b-pt-224 GemmaTokenizer 257152" in (out_dir / "tunnel_server.log").read_text()
    assert "tokenizer.tar" in (rem / "manifest.sha256").read_text()
    assert (rem / "tokenizer.tar").is_file()
    sm = json.loads((out_dir / "tunnel_smoke.json").read_text())
    assert sm["total_actions_checked"] == 25 and sm["all_actions_finite"] is True


@pytest.mark.parametrize("diag_mode", ["pull_after_429", "pull_fails_preserves_rc"])
def test_eval_tunnel_early_exit_pulls_remote_diag_before_stop_and_preserves_rc(tmp_path, diag_mode):
    """When tunnel SSH exits early before ready (ssh rc=255 -> launcher rc=10):
      - records tunnel_ssh_rc=255 in tunnel_exit_rc.txt
      - pulls /content/eval_diag/* into remote_diag/ (retrying once on HTTP 429) BEFORE stop -s
      - redacts secrets in pulled diag files
      - preserves original rc=10 even if diagnostic pull fails.
    Fails on parent a05f551."""
    ckpt, sha = _make_ckpt_fixture(tmp_path / "ckpt")
    tok_dir = tmp_path / "tok"
    (tok_dir / "refs").mkdir(parents=True)
    (tok_dir / "snapshots").mkdir(parents=True)
    (tok_dir / "refs" / "main").write_text("abc\n")
    port = _free_port()
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 19:40 Colab 평가 진단 GO (코디네이터)\n")

    rem_diag = tmp_path / "rem_diag"
    rem_diag.mkdir()
    (rem_diag / "vm_info.txt").write_text("Mem: 53000 10000 43000\nNVIDIA L4\n")
    (rem_diag / "stages.log").write_text("STAGE=2026-12-07T10:30:00Z server_start\n")
    (rem_diag / "mem_samples.csv").write_text("utc,mem_used_mb,mem_avail_mb,gpu_used_mib,srv_rss_kb\n2026-12-07T10:30:02Z,12000,41000,1500,8000000\n")
    (rem_diag / "server.rc").write_text("137\n")
    (rem_diag / "server_stdout.log").write_text("Loading model Bearer SECRET_DIAG_99\n")
    diag_tar = tmp_path / "diag_src.tar"
    subprocess.run(["tar", "-cf", str(diag_tar), "-C", str(rem_diag), "."], check=True)

    act = tmp_path / "active.flag"
    calls = tmp_path / "calls.log"
    diag_cnt = tmp_path / "diag_cnt.txt"
    stub_colab = tmp_path / "fake_colab"
    stub_colab.write_text(textwrap.dedent(f"""\
        #!/usr/bin/env bash
        echo "$1 $2 $3" >> "{calls}"
        case "$1" in
          sessions) [ -f "{act}" ] && echo "[pi05-eval-diag-r5] m-s-diag | Hardware: L4 | Running"; exit 0 ;;
          usage)
            if [ -f "{act}" ]; then
              echo "Current balance: 367.00 compute units"; echo "Usage rate: 2.73/hr"; echo "Active assignments: 1"
            else
              echo "Current balance: 366.90 compute units"; echo "Usage rate: 0.00/hr"; echo "Active assignments: 0"
            fi ;;
          new) touch "{act}"; exit 0 ;;
          stop) rm -f "{act}"; exit 0 ;;
          upload) exit 0 ;;
          ssh)
            shift 3
            [ "$1" = "--" ] && shift
            cmd="$*"
            if [[ "$cmd" == *"/content/eval_diag"* ]]; then
              n=0; [ -f "{diag_cnt}" ] && n=$(cat "{diag_cnt}"); n=$((n + 1)); echo "$n" > "{diag_cnt}"
              if [ "{diag_mode}" = "pull_fails_preserves_rc" ]; then
                echo "ssh unreachable" >&2
                exit 255
              fi
              if [ "$n" -eq 1 ]; then
                echo "[colab] Already-active SSH session (HTTP 429)" >&2
                exit 255
              fi
              cat "{diag_tar}"
              exit 0
            fi
            cat >/dev/null
            exit 0 ;;
        esac
    """))
    stub_colab.chmod(0o755)

    stub_ssh = tmp_path / "fake_ssh"
    stub_ssh.write_text(textwrap.dedent("""\
        #!/usr/bin/env bash
        echo "EVAL_TOKENIZER_OK=google/paligemma-3b-pt-224 GemmaTokenizer 257152"
        echo "Connection to colab-runtime closed by remote host." >&2
        exit 255
    """))
    stub_ssh.chmod(0o755)

    out_dir = tmp_path / f"out_{diag_mode}"
    r = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-diag-r5", "--run-tag", "r5", "--ckpt", str(ckpt),
         "--local-port", str(port), "--expect-adapter-sha256", sha, "--smoke-only",
         "--go", "--decision-ts", "2026-12-07 19:40", "--out-dir", str(out_dir)],
        capture_output=True, text=True,
        env=dict(
            os.environ,
            PI05_PY=sys.executable,
            PI05_DECISIONS_FILE=str(dec),
            PI05_COLAB_BIN=str(stub_colab),
            PI05_SSH_BIN=str(stub_ssh),
            PI05_LOCAL_TOK=str(tok_dir),
            PI05_DIAG_RETRY_WAIT_S="0",
        ),
        check=False,
    )
    assert r.returncode == 10, r.stdout + r.stderr
    assert "tunnel_ssh_rc=255" in (out_dir / "tunnel_exit_rc.txt").read_text()
    assert "ssh_rc=255" in (out_dir / "TUNNEL_FAILED").read_text()
    c_lines = calls.read_text().splitlines()
    # Diag ssh call must happen BEFORE stop -s
    stop_idx = next(i for i, c in enumerate(c_lines) if c.startswith("stop -s pi05-eval-diag-r5"))
    ssh_idxs = [i for i, c in enumerate(c_lines) if c.startswith("ssh -s pi05-eval-diag-r5")]
    assert len(ssh_idxs) >= 2 and max(ssh_idxs) < stop_idx

    if diag_mode == "pull_after_429":
        assert int(diag_cnt.read_text().strip()) == 2
        assert (out_dir / "remote_diag" / "vm_info.txt").is_file()
        assert (out_dir / "remote_diag" / "mem_samples.csv").is_file()
        assert (out_dir / "remote_diag" / "server.rc").read_text().strip() == "137"
        srv_out = (out_dir / "remote_diag" / "server_stdout.log").read_text()
        assert "SECRET_DIAG_99" not in srv_out and "[REDACTED]" in srv_out


def test_chunk_transfer_bit_exact_equivalence_and_legacy_compat():
    """Verify want_chunk=True in policy_server.select_action_reply + elrobot_joint_policy.run_episode:
      1. Produces bit-exact (0.0 max diff) actions vs per-tick want_chunk=False across chunk boundaries
         (ticks=25 with n_action_steps=20) and episode resets (2 consecutive episodes).
      2. Sends only ceil(ticks / 20) RPCs instead of ticks RPCs.
      3. Preserves 100% compatibility with legacy single-(7,) servers (e.g. replay_server.py).
    Fails on parent 19c8316."""
    from collections import deque
    import numpy as np
    import torch

    sys.path.insert(0, str(REPO / "scripts" / "cutting"))
    sys.path.insert(0, str(REPO / "scripts" / "cutting" / "policy"))
    import elrobot_joint_policy as JP
    import policy_server as PS
    from policy_wire import pack

    class _QueuedPolicy:
        def __init__(self, n_action_steps=20):
            self.n_action_steps = n_action_steps
            self._action_queue = deque()
            self.chunk_calls = 0

        def reset(self):
            self._action_queue.clear()

        def select_action(self, batch):
            if not self._action_queue:
                self.chunk_calls += 1
                seed = int(round(float(batch["observation.state"].sum().item()) * 1000)) + self.chunk_calls * 17
                gen = torch.Generator().manual_seed(seed & 0x7FFFFFFF)
                chunk = torch.randn((self.n_action_steps, 1, 7), generator=gen, dtype=torch.float32) * 0.25
                for i in range(self.n_action_steps):
                    self._action_queue.append(chunk[i])
            return self._action_queue.popleft()

    scale = torch.tensor([1.2, 0.9, 1.1, 0.8, 1.3, 0.95, 1.05], dtype=torch.float32)
    offset = torch.tensor([0.05, -0.02, 0.01, -0.04, 0.03, 0.0, -0.01], dtype=torch.float32)
    pre = lambda obs: obs
    post = lambda act: act * scale + offset

    class _FakeArm:
        def __init__(self):
            self.q_last = np.zeros(7, dtype=np.float64)

        def command_joints(self, q):
            self.q_last = np.asarray(q, dtype=np.float64).copy()

        def hand_pose(self, q):
            return np.eye(4, dtype=np.float64)

    class _FakeCoupler:
        blown = False

    class _FakeRun:
        def __init__(self):
            self.arm = _FakeArm()
            self.coupler = _FakeCoupler()
            self.every = 2
            self.K_in_E = np.eye(4)
            self.auto = True
            self.phase = "policy"
            self.step_i = 0

        def capture(self):
            self.step_i += 1
            st = np.concatenate([self.arm.q_last, np.zeros(9)], axis=0).astype(np.float32)
            return {"state": st, "t": self.step_i * 0.1}

        def step(self, E, gripper):
            pass

    class _InMemConn:
        def __init__(self, policy, *, allow_chunk: bool, force_legacy_single: bool = False):
            self.policy = policy
            self.allow_chunk = allow_chunk
            self.force_legacy_single = force_legacy_single
            self.act_rpcs = 0
            self._reply = None

        def send(self, msg):
            if msg["cmd"] == "reset":
                self.policy.reset()
                self._reply = "ok"
            elif msg["cmd"] == "act":
                self.act_rpcs += 1
                st = np.frombuffer(msg["state"][2], dtype=msg["state"][0]).reshape(msg["state"][1]).copy()
                obs = {"observation.state": torch.from_numpy(st).float()}
                want = False if self.force_legacy_single else bool(msg.get("want_chunk", False))
                arr = PS.select_action_reply(self.policy, pre, post, obs, want_chunk=want, allow_chunk=self.allow_chunk)
                self._reply = pack(arr)

        def recv(self):
            return self._reply

    meta = {"keep_fingers": False, "state_columns": list(range(7))}
    limits = np.column_stack([np.full(7, -3.0), np.full(7, 3.0)])
    msg_fn = lambda tick, st: {"cmd": "act", "state": pack(st)}

    # Reference: per-tick single-action RPC (legacy behavior, 25 + 22 = 47 RPCs)
    pol_ref = _QueuedPolicy(20)
    conn_ref = _InMemConn(pol_ref, allow_chunk=False)
    _, arr_ref1, _ = JP.run_episode(_FakeRun(), conn_ref, meta, limits, 25, msg_fn, 0.0)
    _, arr_ref2, _ = JP.run_episode(_FakeRun(), conn_ref, meta, limits, 22, msg_fn, 0.0)
    assert conn_ref.act_rpcs == 47

    # Chunk transfer: want_chunk=True, allow_chunk=True -> only 2 + 2 = 4 RPCs, bit-exact 0.0 diff!
    pol_chk = _QueuedPolicy(20)
    conn_chk = _InMemConn(pol_chk, allow_chunk=True)
    _, arr_chk1, _ = JP.run_episode(_FakeRun(), conn_chk, meta, limits, 25, msg_fn, 0.0)
    _, arr_chk2, _ = JP.run_episode(_FakeRun(), conn_chk, meta, limits, 22, msg_fn, 0.0)
    assert conn_chk.act_rpcs == 4
    assert np.array_equal(arr_ref1["policy_target"], arr_chk1["policy_target"])
    assert np.array_equal(arr_ref2["policy_target"], arr_chk2["policy_target"])

    # Legacy server returning 1D (7,) even when client sends want_chunk=True -> exact same targets
    pol_leg = _QueuedPolicy(20)
    conn_leg = _InMemConn(pol_leg, allow_chunk=True, force_legacy_single=True)
    _, arr_leg1, _ = JP.run_episode(_FakeRun(), conn_leg, meta, limits, 25, msg_fn, 0.0)
    assert conn_leg.act_rpcs == 25
    assert np.array_equal(arr_ref1["policy_target"], arr_leg1["policy_target"])


def test_eval_tunnel_smoke_real_frames_chunk_and_budget_metrics(tmp_path):
    """Verify eval_tunnel_smoke.py with real camera frames + want_chunk=True sends only 6 remote RPCs
    for 25 actions (19 local cached pops) and reports complete 80-ep and 10-ep budget metrics."""
    import importlib.util
    import threading
    from multiprocessing.connection import Listener
    import numpy as np

    sys.path.insert(0, str(REPO / "scripts" / "cutting" / "policy"))
    from policy_wire import pack

    spec = importlib.util.spec_from_file_location("eval_tunnel_smoke", SMOKE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    port = _free_port()
    rpc_count = {"act": 0}

    def _serve():
        with Listener(("127.0.0.1", port), authkey=b"tofu") as listener:
            conn = listener.accept()
            while True:
                try:
                    msg = conn.recv()
                except EOFError:
                    break
                if msg["cmd"] == "reset":
                    conn.send("ok")
                elif msg["cmd"] == "act":
                    rpc_count["act"] += 1
                    assert msg.get("want_chunk") is True
                    chunk = np.linspace(-0.3, 0.3, 20 * 7, dtype=np.float32).reshape(20, 7)
                    conn.send(pack(chunk))

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    real_npz = Path((os.environ.get("SIMFOUNDRY_LOGS", "simfoundry_logs") + '/one_arm_elrobot/dice_runner/demos/demo_4d071e9_kitchen_mesh_v5b_visual_mat_r1/chunk_00000/ep_00000.npz'))
    if not real_npz.is_file():
        real_npz = tmp_path / "demo_fixture.npz"
        np.savez(
            real_npz,
            state=np.zeros((10, 16), dtype=np.float32),
            images_top=np.full((10, 224, 304, 3), 127, dtype=np.uint8),
            images_wrist=np.full((10, 224, 224, 3), 64, dtype=np.uint8),
        )
    res = mod.run_tunnel_smoke(port, real_frames_npz=real_npz)
    t.join(timeout=5)

    assert res["schema"] == "elrobot_pi05_eval_tunnel_smoke/v2"
    assert res["returned_chunk_len"] == 20
    assert res["remote_rpcs_sent"] == 6 and rpc_count["act"] == 6
    assert res["total_actions_checked"] == 25 and res["all_actions_finite"] is True
    assert res["pass_80ep_le_12h"] is True and res["pass_10ep_lt_75m"] is True
    assert res["frame_source"] == f"real_npz:{real_npz}"


def test_chunk_transfer_allowed_safety_guards():
    """Verify chunk_transfer_allowed enforces checkpoint config, postprocessor steps, and policy type;
    rejected configs fall back to single-step (7,) replies and oversized chunks are rejected by read_actions."""
    from collections import deque
    import types
    import numpy as np
    import pytest
    import torch

    sys.path.insert(0, str(REPO / "scripts" / "cutting" / "policy"))
    sys.path.insert(0, str(REPO / "scripts" / "cutting"))
    import policy_server as PS
    import elrobot_joint_policy as JP
    from policy_wire import pack

    class UnnormalizerProcessorStep:
        pass

    class DeviceProcessorStep:
        pass

    class AbsoluteActionsProcessorStep:
        def __init__(self, enabled):
            self.enabled = enabled

    class CustomStatefulStep:
        pass

    class _Post:
        def __init__(self, steps):
            self.steps = steps

        def __call__(self, x):
            return x

    def _pol(ptype="pi05", te_coeff=None, rel_act=False):
        cfg = types.SimpleNamespace(type=ptype, temporal_ensemble_coeff=te_coeff, use_relative_actions=rel_act)
        p = types.SimpleNamespace(config=cfg, _action_queue=deque([torch.zeros(1, 7) for _ in range(19)]))
        p.select_action = lambda batch: torch.ones(1, 7)
        return p

    safe_post = _Post([UnnormalizerProcessorStep(), AbsoluteActionsProcessorStep(enabled=False), DeviceProcessorStep()])
    assert PS.chunk_transfer_allowed(_pol("pi05"), safe_post) is True
    assert PS.chunk_transfer_allowed(_pol("act"), safe_post) is True

    # Reject CLI temporal ensemble or dice_variant A/B
    assert PS.chunk_transfer_allowed(_pol("pi05"), safe_post, temporal_ensemble_arg=0.01) is False
    assert PS.chunk_transfer_allowed(_pol("pi05"), safe_post, dice_variant="A") is False
    assert PS.chunk_transfer_allowed(_pol("pi05"), safe_post, dice_variant="B") is False

    # Reject checkpoint config temporal_ensemble_coeff or use_relative_actions
    assert PS.chunk_transfer_allowed(_pol("pi05", te_coeff=0.01), safe_post) is False
    assert PS.chunk_transfer_allowed(_pol("pi05", rel_act=True), safe_post) is False

    # Reject enabled AbsoluteActionsProcessorStep, unknown/stateful step, or opaque postprocessor
    assert PS.chunk_transfer_allowed(_pol("pi05"), _Post([AbsoluteActionsProcessorStep(enabled=True)])) is False
    assert PS.chunk_transfer_allowed(_pol("pi05"), _Post([UnnormalizerProcessorStep(), CustomStatefulStep()])) is False
    assert PS.chunk_transfer_allowed(_pol("pi05"), lambda x: x) is False

    # Reject unsupported policy type even if it has a private _action_queue -> falls back to 1D (7,)
    unsup = _pol("diffusion")
    allow = PS.chunk_transfer_allowed(unsup, safe_post)
    assert allow is False
    arr = PS.select_action_reply(unsup, lambda o: o, safe_post, {}, want_chunk=True, allow_chunk=allow)
    assert arr.shape == (7,)

    # read_actions rejects oversized chunks (> MAX_CHUNK_LEN)
    with pytest.raises(RuntimeError):
        JP.read_actions(pack(np.zeros((JP.MAX_CHUNK_LEN + 1, 7), dtype=np.float32)))


def test_eval_tunnel_smoke_missing_real_frames_fails_and_zero_colab_calls(tmp_path):
    """Verify missing real-frames NPZ raises explicitly (no silent synthetic fallback) and
    launch_pi05_eval_tunnel.sh --smoke-only fails at 0-CU preflight with 0 Colab CLI calls."""
    import importlib.util
    import pytest

    spec = importlib.util.spec_from_file_location("eval_tunnel_smoke", SMOKE_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    missing_npz = tmp_path / "does_not_exist.npz"
    with pytest.raises(FileNotFoundError):
        mod.run_tunnel_smoke(16000, real_frames_npz=missing_npz)
    with pytest.raises(ValueError):
        mod.run_tunnel_smoke(16000, real_frames_npz=None)

    ckpt, sha = _make_ckpt_fixture(tmp_path / "ckpt_missing_npz")
    tok_dir = tmp_path / "tok_cache"
    (tok_dir / "refs").mkdir(parents=True)
    (tok_dir / "refs" / "main").write_text("rev1\n", encoding="utf-8")
    (tok_dir / "snapshots" / "rev1").mkdir(parents=True)
    dec = tmp_path / "DECISIONS.md"
    dec.write_text("## 2026-12-07 20:20 GO smoke\n", encoding="utf-8")
    colab_log = tmp_path / "colab_calls.log"
    fake_colab = tmp_path / "fake_colab"
    fake_colab.write_text(
        f"#!/usr/bin/env bash\necho \"$@\" >> {colab_log}\nexit 0\n",
        encoding="utf-8",
    )
    fake_colab.chmod(0o755)
    out_dir = tmp_path / "out_missing_npz"
    env = dict(
        os.environ,
        PI05_PY=sys.executable,
        PI05_DECISIONS_FILE=str(dec),
        PI05_LOCAL_TOK=str(tok_dir),
        PI05_COLAB_BIN=str(fake_colab),
        PI05_SMOKE_REAL_FRAMES_NPZ=str(missing_npz),
    )

    r = subprocess.run(
        ["bash", str(LAUNCH_SH), "pi05-eval-005500-smoke-r6", "--run-tag", "r6",
         "--ckpt", str(ckpt), "--out-dir", str(out_dir),
         "--local-port", str(_free_port()), "--expect-adapter-sha256", sha,
         "--smoke-only", "--go", "--decision-ts", "2026-12-07 20:20"],
        capture_output=True, text=True, env=env,
    )
    assert r.returncode == 2
    assert "requires existing real-frames NPZ" in r.stderr
    assert not colab_log.exists(), f"expected 0 Colab CLI calls, got: {colab_log.read_text()}"
