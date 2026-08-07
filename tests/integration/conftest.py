"""
Shared fixtures for tests/integration/ (Module 1+).

Loads .env once at import time (python-dotenv, same pattern as
notebooks/test_mcp_server.ipynb) so OPENAI_API_KEY is available before any
test module's `pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), ...)`
is evaluated at collection time -- conftest.py is always imported before the
test modules in its directory.

Also re-seeds the customers DB before every integration test (autouse), on
top of the session-scoped `mcp_server_url` fixture (tests/conftest.py, one
real src/mcp_server.py instance for the whole session). Running the reset
before EACH test rather than once means file/module run order never matters:
whichever real-model scenario runs next always starts from the canonical
10-row seed data (id 3 = Carol White/active, id 4 = David Brown/disabled).
"""

import sys
from pathlib import Path

import pytest
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

load_dotenv(REPO_ROOT / ".env")

import mcp_server  # noqa: E402  (import after sys.path mutation, by design)


@pytest.fixture(autouse=True)
def reset_customers_db(mcp_server_url):
    """Re-seed the customers DB to the canonical 10-row fixture before every
    integration test, so real-model tool calls in one test never leak state
    into another."""
    mcp_server.init_database()
    yield
