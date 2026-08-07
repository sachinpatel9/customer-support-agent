# MCP + Multi-Agent Customer Support Demo

An educational demo that grew from a single Model Context Protocol (MCP) server into a
full two-agent customer support system. It has two layers you can use independently or
together:

1. **An MCP server** (`src/mcp_server.py`) — a Flask/SQLite HTTP+SSE server exposing 6
   customer-management tools (get, list, add, update, disable, activate).
2. **A two-agent system** (`src/agents/`, `src/customer_support/`) — a user-facing
   **Coordinator** agent that delegates customer-data work to a **Data Agent**, the only
   agent with MCP access, built on Google ADK with OpenAI `gpt-4o` as the model.

An automated single-agent test notebook (`notebooks/test_mcp_server.ipynb`) is also
included — see [below](#automated-single-agent-test-notebook).

If you just want to run the system and chat with it, skip to
[Quick start](#quick-start-launch-the-two-agent-system) below.

## Architecture

The Coordinator is the only agent the user talks to. It has no database access itself —
it delegates customer-data requests to the Data Agent, which is the only agent wired to
the MCP server.

```
                 ┌─────────────┐
   User  ──────▶ │ Coordinator │   (mode="chat", root agent, no direct MCP access)
                 │   Agent     │
                 └──────┬──────┘
                         │ delegates via sub_agents=[data_agent]
                         │ (ADK auto-wraps it as a callable tool)
                         ▼
                 ┌─────────────┐
                 │ Data Agent  │   (mode="single_turn", the ONLY agent with MCP tools)
                 └──────┬──────┘
                         │ McpToolset (Streamable HTTP)
                         ▼
                 ┌─────────────┐
                 │ MCP Server  │   POST /mcp  (Flask + SSE, JSON-RPC 2.0)
                 │ (Flask)     │   GET  /health
                 └──────┬──────┘
                         ▼
                 ┌─────────────┐
                 │ SQLite DB   │   customers table
                 └─────────────┘
```

Both agents share a single `ToolCallTracer` (`src/agents/tracing.py`), which records
every tool call — the Coordinator's handoff into the Data Agent, and the Data Agent's
own MCP calls — as an ordered log. This is what lets tests show the full cross-agent
call sequence, not just the final answer.

The Data Agent's instructions enforce a **verify-after-write rule**: after any write
(`add_customer`, `update_customer`, `disable_customer`, `activate_customer`) it must
call `get_customer` again before reporting success, so answers are never based on the
write call alone.

## Quick start: launch the two-agent system

This is the fastest way to see the whole system working. Two terminals: one for the MCP
server, one for the agent UI.

### 1. Clone and install

```bash
git clone https://github.com/sachinpatel9/customer-support-agent.git
cd customer-support-agent

python3 -m venv .venv          # optional but recommended
source .venv/bin/activate

pip install -r src/requirements.txt
```

`src/requirements.txt` installs Flask, flask-cors, requests, `google-adk[extensions]`,
and pytest/pytest-asyncio (the ADK web UI, agent framework, and MCP client all come from
`google-adk[extensions]`).

### 2. Add your OpenAI API key

The agents run on OpenAI `gpt-4o` via ADK's `LiteLlm` wrapper.

```bash
cp .env.example .env
# then edit .env and set:
# OPENAI_API_KEY=sk-...
```

### 3. Start the MCP server (terminal 1)

```bash
python src/mcp_server.py
```

This initializes a fresh SQLite database (`src/customers.db`, 10 seed customers) and
serves the MCP endpoint at `http://127.0.0.1:5001/mcp` (health check at
`http://127.0.0.1:5001/health`).

- Default port is **5001**, not 5000 — on macOS, AirPlay Receiver binds port 5000 by
  default, so 5001 avoids the conflict. Override with `MCP_PORT` if you need a different
  port.
- Leave this running; the agent UI in step 4 talks to it over HTTP.

You should see console output confirming the database was initialized and the server
started. Hitting `/health` in a browser confirms it's alive — it returns
`{"server":"customer-management-mcp-server","status":"healthy","version":"1.0.0"}`.

### 4. Launch the agent UI (terminal 2)

```bash
adk web src --port 8765 --no-reload
```

Point `adk web` at the `src` directory (not the `customer_support` package directly) —
ADK's loader auto-discovers `customer_support.agent.root_agent` from there and registers
it as an app named `customer_support`. This exact invocation was confirmed working
during development (verified via `GET /list-apps` returning `["customer_support"]`).

Then open **http://127.0.0.1:8765** in a browser. The `customer_support` app should
auto-load in the app selector.

If your MCP server is running somewhere other than
`http://127.0.0.1:5001/mcp`, set `MCP_SERVER_URL` before starting `adk web`:

```bash
export MCP_SERVER_URL="http://127.0.0.1:5001/mcp"
```

### 5. Try it

Start a new session and try prompts like:

- `Find customer ID 3 and summarize their account information.`
- `Find customer ID 3, update the phone number to 312-555-0198, and confirm the change.`
- `Disable customer ID 4 and confirm the new status.`

These are drawn directly from the system tests in `tests/system/TEST_RESULTS.md`, so
they're known to work end-to-end against a real `gpt-4o`.

In the ADK web UI's event graph you can watch the Coordinator hand off to the Data
Agent (e.g. a `customer_data_agent(...)` function call with the delegated request text),
followed by the Data Agent's own MCP tool calls (`get_customer`, `update_customer`,
etc.) and, for writes, a re-verification `get_customer` before the final answer is
returned to the Coordinator and shown to the user.

## Project structure

```
.
├── notebooks/
│   └── test_mcp_server.ipynb      # Automated single-agent test notebook (local, OpenAI)
├── src/
│   ├── mcp_server.py              # Standalone local MCP server (Flask + SQLite)
│   ├── requirements.txt
│   ├── agents/
│   │   ├── data_agent.py          # Module 1: Data Agent (MCP access)
│   │   ├── coordinator_agent.py   # Module 2: Coordinator (user-facing, delegates)
│   │   ├── tracing.py             # ToolCallTracer: shared cross-agent call log
│   │   └── mcp_support.py         # MCP client / rate-limit retry helpers
│   └── customer_support/
│       └── agent.py               # Module 3: `adk web` entry point (root_agent)
├── tests/
│   ├── unit/                      # FakeLlm-based, no network/API calls
│   ├── integration/                # Real OpenAI API + real local MCP server
│   └── system/                    # 5 real end-to-end scenarios + TEST_RESULTS.md
└── .env.example
```

## Testing

```bash
pip install -r src/requirements.txt   # includes pytest, pytest-asyncio
pytest tests/
```

Tests are split into three tiers:

- **`tests/unit/`** — uses a scriptable `FakeLlm` (`tests/fakes.py`) instead of a real
  model, so it runs fast, free, and offline. Covers tracing, MCP helpers, and both
  agents' wiring.
- **`tests/integration/`** — uses the real OpenAI API against a real local MCP server to
  prove actual tool-selection behavior (e.g. the Data Agent's verify-after-write
  sequence, the Coordinator's delegate/no-delegate decision). Automatically skipped if
  `OPENAI_API_KEY` isn't set.
- **`tests/system/`** — 5 full end-to-end scenarios through the real Coordinator → Data
  Agent → MCP server chain, driven against the real OpenAI API. Also skipped without an
  API key. A `pytest_sessionfinish` hook regenerates
  [`tests/system/TEST_RESULTS.md`](tests/system/TEST_RESULTS.md) from the actual run, so
  it's real evidence, not hand-written documentation. All 5 scenarios pass, e.g.:

  | Test Request | Actual Result | Pass/Fail |
  |---|---|---|
  | Find customer ID 3 and summarize their account information. | `get_customer(customer_id=3)` → Carol White, carol.white@email.com; summary confirmed. | PASS |
  | Disable customer ID 4 and confirm the new status. | `disable_customer(4)` → `get_customer(4)` confirmed status=disabled. | PASS |

  See the full table in [`tests/system/TEST_RESULTS.md`](tests/system/TEST_RESULTS.md).

Across all three tiers there are 76 tests total. The unit tier needs no API key; the
integration and system tiers need `OPENAI_API_KEY` set (in `.env` or your shell) and
will skip themselves cleanly if it's absent.

## The MCP server on its own

`src/mcp_server.py` implements an HTTP+SSE MCP server on top of Flask and SQLite, speaking MCP protocol
version `2024-11-05` over a single `POST /mcp` endpoint (`initialize`, `tools/list`,
`tools/call`), plus a plain `GET /health` check.

### The 6 tools

| Tool | Description | Parameters |
|------|-------------|------------|
| `get_customer` | Retrieve customer by ID | `customer_id` (int) |
| `list_customers` | List all or filtered customers | `status` (optional: `active`, `disabled`) |
| `add_customer` | Create new customer | `name` (required), `email`, `phone` (optional) |
| `update_customer` | Update customer info | `customer_id` (int), `name`, `email`, `phone` (optional) |
| `disable_customer` | Deactivate account | `customer_id` (int) |
| `activate_customer` | Reactivate account | `customer_id` (int) |

### Testing the server with MCP Inspector

MCP Inspector is a visual client for exercising an MCP server directly, independent of
any agent framework.

```bash
npx @modelcontextprotocol/inspector
```

With `src/mcp_server.py` running, point Inspector at `http://127.0.0.1:5001/mcp` and
connect. You'll see all 6 tools listed (`get_customer`, `list_customers`,
`add_customer`, `update_customer`, `disable_customer`, `activate_customer`) and can call
them individually while watching the raw JSON-RPC request/response log.

### Database schema

```sql
CREATE TABLE customers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT,
    phone TEXT,
    status TEXT DEFAULT 'active' CHECK(status IN ('active', 'disabled')),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

Seed data: 10 customers (8 active, 2 disabled).

## Automated single-agent test notebook

Before the two-agent system existed, `notebooks/test_mcp_server.ipynb` validated the MCP
server against a single Google ADK `LlmAgent` (OpenAI `gpt-4o` via ADK's `LiteLlm`
wrapper) across 10 natural-language test cases. It starts `src/mcp_server.py` in-process
— no Colab and no Google API key needed. Needs `OPENAI_API_KEY` in `.env` (same
`.env.example` as the two-agent system). Runs via:

```bash
jupyter nbconvert --to notebook --execute notebooks/test_mcp_server.ipynb
```

## Tech stack

- **Python 3.9+**
- **Flask** + **flask-cors** — MCP server HTTP/SSE transport
- **SQLite** — embedded customer database
- **JSON-RPC 2.0** — MCP message protocol (spec version `2024-11-05`)
- **Google ADK** (`google-adk[extensions]`) — agent framework, `McpToolset`, `adk web`
- **OpenAI `gpt-4o`** via ADK's `LiteLlm` wrapper — the model behind both the Coordinator
  and the Data Agent, and the automated test notebook
- **pytest** / **pytest-asyncio** — test suite

## Known limitations

- **SQLite, single process** — fine for a demo; not built for concurrent production
  load or multiple server instances sharing state.
- **No auth** on the MCP server or agent endpoints — anyone who can reach the port can
  call any tool. Local/demo use only.
- **No persistence guarantees** — `init_database()` drops and recreates the database
  file on every server start.
- **Multi-clause requests can trigger multiple delegate calls** — e.g. "update X and
  show the record" sometimes causes the Coordinator to call `customer_data_agent` more
  than once. Both single- and multi-call decompositions are treated as correct; system
  tests assert "at least one correctly-named delegate call," not "exactly one."

## License
Referenced: adk_customer_agent.ipynb and mcp_customer_demo.ipynb created by Prashant Kulkarni
This educational resource is provided as-is for teaching and learning purposes.

## Acknowledgments

- **Anthropic** — for the Model Context Protocol specification
- **Google** — for the Agent Development Kit (ADK)
- **OpenAI** — for the `gpt-4o` model used by the two-agent system and automated tests
- **Flask community** — for the web framework underlying the MCP server
