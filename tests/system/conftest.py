"""
Shared fixtures + results-table generation for tests/system/ (Module 3).

Loads .env once at import time (python-dotenv), same pattern as
tests/integration/conftest.py, so OPENAI_API_KEY is available before
tests/system/test_end_to_end.py's module-level
`pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), ...)` is evaluated
at collection time.

Also re-seeds the customers DB before every system test (autouse), on top of
the session-scoped `mcp_server_url` fixture (tests/conftest.py, one real
src/mcp_server.py instance for the whole session) -- each of the 5 end-to-end
scenarios starts from the canonical 10-row seed data regardless of run order
or what an earlier scenario mutated.

Results table
-------------
`_ResultsCollector` is a tiny module-level singleton that the 5 scenario
tests in test_end_to_end.py each call `.record(...)` on exactly once (via the
session-scoped `results_collector` fixture below), whether they pass or fail.
`pytest_sessionfinish` renders whatever rows were collected into a markdown
table and writes it to tests/system/TEST_RESULTS.md exactly once, at the very
end of the whole pytest session -- so the file reflects a real run (not
hand-typed), and one scenario failing never prevents the other 4 rows (or the
file itself) from being written, since each test is responsible for
recording its own row inside a try/except before re-raising.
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

RESULTS_PATH = Path(__file__).resolve().parent / "TEST_RESULTS.md"


class _ResultsCollector:
    """Accumulates one row per system-test scenario, in call order."""

    def __init__(self):
        self.rows = []

    def record(self, request_text: str, expected: str, actual: str, passed: bool) -> None:
        self.rows.append((request_text, expected, actual, passed))

    def render_markdown(self) -> str:
        header = "| Test Request | Expected Tool or Behavior | Actual Result | Pass/Fail |"
        divider = "|---|---|---|---|"
        lines = [header, divider]
        for request_text, expected, actual, passed in self.rows:
            status = "PASS" if passed else "FAIL"
            lines.append(
                "| {req} | {exp} | {act} | {status} |".format(
                    req=_escape_cell(request_text),
                    exp=_escape_cell(expected),
                    act=_escape_cell(actual),
                    status=status,
                )
            )
        return "\n".join(lines) + "\n"


def _escape_cell(text: str) -> str:
    """Keep a value from breaking the markdown table's row structure."""
    return str(text).replace("|", "\\|").replace("\n", " ")


_collector = _ResultsCollector()


@pytest.fixture(scope="session")
def results_collector() -> _ResultsCollector:
    """The shared collector every scenario in test_end_to_end.py records
    its row into. Session-scoped so all 5 tests share the same instance."""
    return _collector


@pytest.fixture(autouse=True)
def reset_customers_db(mcp_server_url):
    mcp_server.init_database()
    yield


def pytest_sessionfinish(session, exitstatus):
    """Write tests/system/TEST_RESULTS.md exactly once, covering every row
    recorded during the session (including FAIL rows) -- runs regardless of
    whether any test failed."""
    if not _collector.rows:
        return
    RESULTS_PATH.write_text(_collector.render_markdown())
