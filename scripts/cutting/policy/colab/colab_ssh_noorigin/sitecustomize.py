# SPDX-FileCopyrightText: Copyright (c) 2026 SimFoundry contributors
# SPDX-License-Identifier: Apache-2.0
"""PYTHONPATH shim for google-colab-cli 0.8.0 SSH WebSocket 403 workaround (googlecolab/google-colab-cli#325).

Wraps ``websocket.WebSocket.connect`` with ``options.setdefault("suppress_origin", True)`` so the
``/colab/ssh`` WebSocket upgrade omits the ``Origin`` header, including in OpenSSH's ProxyCommand child
process (``/bin/sh -c "... python -m colab_cli.cli ssh --proxy-mode"``). No-op on CLI 0.8.1+.
"""

try:
    import websocket as _ws
except ImportError:
    _ws = None

if _ws is not None and not getattr(_ws.WebSocket.connect, "_colab_ssh_noorigin_patched", False):
    _orig_connect = _ws.WebSocket.connect

    def _connect_no_origin(self, url, **options):
        options.setdefault("suppress_origin", True)
        return _orig_connect(self, url, **options)

    _connect_no_origin._colab_ssh_noorigin_patched = True
    _ws.WebSocket.connect = _connect_no_origin
