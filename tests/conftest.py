"""
Shared pytest fixtures for Module 0 (shared infrastructure) tests.

Puts `src/` on sys.path so tests can `import mcp_server` and, once the Build
Agent implements them, `import agents.mcp_support` / `import agents.tracing`.

Provides a session-scoped fixture that boots a REAL instance of
`src/mcp_server.py` (Flask + sqlite) on a free local port, mirroring exactly
how `notebooks/test_mcp_server.ipynb` (cell 5) starts it: import the module,
call `init_database()`, run `app.run()` in a background daemon thread, poll
`/health` until it responds.
"""

import socket
import sys
import threading
import time
from pathlib import Path

import pytest
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mcp_server  # noqa: E402  (import after sys.path mutation, by design)


def _free_port() -> int:
    """Ask the OS for a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def mcp_server_url() -> str:
    """Start a real mcp_server.py instance once for the whole test session.

    Returns the base MCP endpoint URL, e.g. "http://127.0.0.1:54231/mcp".
    Seed data matches README.md: 10 customers, IDs 1-10 (id 4 and 8 are
    'disabled', the rest 'active').
    """
    mcp_server.init_database()
    port = _free_port()

    def _run():
        mcp_server.app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()

    base_url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 10
    last_error = None
    while time.monotonic() < deadline:
        try:
            resp = requests.get(f"{base_url}/health", timeout=1)
            if resp.status_code == 200:
                break
        except requests.exceptions.ConnectionError as exc:
            last_error = exc
            time.sleep(0.1)
    else:
        raise RuntimeError(f"mcp_server did not start in time: {last_error}")

    return f"{base_url}/mcp"
