"""
Shared fixtures for tests/unit/ (Module 1+).

Adds a per-test database reset on top of the session-scoped `mcp_server_url`
fixture (tests/conftest.py, which boots one real src/mcp_server.py instance
for the whole test session). Re-seeding the sqlite file before a test is
enough to give it a clean slate -- the already-running Flask server picks up
the fresh rows on its next query, so there's no need to restart the server
(or the thread) per test.
"""

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import mcp_server  # noqa: E402  (import after sys.path mutation, by design)


@pytest.fixture
def reset_customers_db(mcp_server_url):
    """Re-seed the customers DB to the canonical 10-row fixture.

    Depends on `mcp_server_url` purely for ordering: it guarantees the real
    server (and the sys.path setup it needs) is already up before this
    fixture rewrites the sqlite file underneath it. Seed data matches
    README.md: 10 customers, id 3 = Carol White (active), id 4 = David Brown
    (disabled).
    """
    mcp_server.init_database()
    yield
