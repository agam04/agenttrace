# agentrace

[![CI](https://github.com/agam04/agentrace/actions/workflows/ci.yml/badge.svg)](https://github.com/agam04/agentrace/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![PyPI](https://img.shields.io/pypi/v/agentrace.svg)](https://pypi.org/project/agentrace/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

**Lightweight tracing and observability for AI agents. Drop a decorator, see everything.**

agentrace gives you full visibility into every step of your AI agent workflows — which tool was called, what the LLM decided, token costs, latency, and where things broke. No SaaS vendor, no cloud account, no telemetry leaving your machine.

```
┌─ Trace: support_agent [2.34s] ✓
│  ├─ 🤖 LLM: gpt-4o [1.82s] 45→8 tok ($0.0003) [gpt-4o] ✓
│  ├─ 🔍 RETRIEVAL: search_knowledge_base [0.45s] ✓
│  └─ 🤖 LLM: gpt-4o [0.07s] 320→62 tok ($0.0021) [gpt-4o] ✓
   Total: 435 tokens · $0.0024 · 2.34s
```

---

## Quick start

```bash
pip install agentrace

# With LLM provider integrations (pick what you need)
pip install agentrace[openai]
pip install agentrace[anthropic]
pip install agentrace[langchain]
pip install agentrace[all]      # everything
```

```python
from agentrace import trace, configure

configure(export="console")  # pretty-print to terminal

@trace(name="my_agent")
def run_agent(query: str) -> str:
    # Any code here gets traced automatically
    return "Your answer here"

run_agent("What is the meaning of life?")
```

That's it. You'll see a beautiful span tree in your terminal.

---

## Features

- **`@trace` decorator** — wrap any function, sync or async, in one line
- **Context manager API** — fine-grained span control for complex workflows
- **Auto-instrumentation** — zero-change tracing for OpenAI and Anthropic API calls
- **LangChain integration** — drop-in callback handler
- **Cost tracking** — token usage → dollar cost for GPT-4, Claude, Gemini, and more
- **Latency analysis** — P50/P95/P99 breakdowns per span type
- **Error detection** — error rates, common failure patterns, loop detection
- **Rich terminal output** — colour-coded span trees with icons
- **SQLite storage** — zero external dependencies, everything local
- **JSON Lines export** — pipe to Datadog, ELK, CloudWatch
- **Web UI** — beautiful single-file trace viewer with charts (`agentrace serve`)
- **Thread-safe + async-safe** — works with asyncio and concurrent threads

---

## Supported providers

| Provider | Auto-instrument | Manual |
|---|---|---|
| OpenAI (GPT-4, GPT-4o, etc.) | `patch_openai()` | ✓ |
| Anthropic (Claude Sonnet, Haiku, etc.) | `patch_anthropic()` | ✓ |
| LangChain (chains, agents, tools) | `AgentraceCallbackHandler` | ✓ |
| Any custom code | — | `@trace` / context manager |

---

## Usage

### Option 1: Decorator

```python
from agentrace import trace, configure

configure(export="sqlite", db_path="./traces.db")

@trace(name="customer_support_agent")
def run_agent(query: str) -> str:
    # your agent code
    return answer
```

### Option 2: Context manager

```python
from agentrace import tracer, configure

configure(export="sqlite")

def run_agent(user_query: str) -> str:
    with tracer.start_trace("support_agent", input=user_query) as t:
        with t.span("classify_intent", span_type="LLM", model="gpt-4o") as s:
            intent = classify(user_query)
            s.set_output(intent)
            s.set_tokens(input=45, output=8)

        with t.span("search_docs", span_type="RETRIEVAL") as s:
            docs = search(intent)
            s.set_output(docs)

        with t.span("generate_response", span_type="LLM", model="gpt-4o") as s:
            answer = generate(docs, user_query)
            s.set_output(answer)
            s.set_tokens(input=320, output=62)

        t.set_output(answer)
    return answer
```

### Option 3: Auto-instrumentation

```python
from agentrace import configure
from agentrace.integrations import patch_openai
import openai

configure(export="sqlite", db_path="./traces.db")
patch_openai()  # ← one line, all OpenAI calls are now traced

client = openai.OpenAI()
response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Explain MCP"}],
)
# Automatically traced — no other changes needed
```

### LangChain

```python
from agentrace.integrations.langchain_cb import AgentraceCallbackHandler

handler = AgentraceCallbackHandler(trace_name="my_chain")
result = chain.invoke({"input": "..."}, config={"callbacks": [handler]})
```

---

## Web UI

```bash
agentrace serve --port 8585 --db ./traces.db
```

Open [http://localhost:8585](http://localhost:8585) to see:
- **Trace list** — all recent traces with status, duration, cost
- **Span tree** — expandable nested view of every LLM call and tool use
- **Dashboard** — cost by model, P50/P95/P99 latency charts, error rate

---

## Configuration

```python
from agentrace import configure

configure(
    export="sqlite",          # "sqlite" | "json" | "console"
    db_path="./traces.db",    # SQLite path
    json_path="./traces.jsonl",  # JSON Lines path
    capture_inputs=True,      # Record prompts
    capture_outputs=True,     # Record responses
    max_content_length=10000, # Truncate long content
    sample_rate=1.0,          # 1.0 = trace everything, 0.1 = 10%
    server_port=8585,
)
```

All settings can also be set via environment variables with the `AGENTRACE_` prefix:

```bash
AGENTRACE_EXPORT=console AGENTRACE_SAMPLE_RATE=0.5 python my_agent.py
```

---

## Analyzers

```python
from agentrace.exporters.sqlite_exporter import SQLiteExporter
from agentrace.analyzers import CostAnalyzer, LatencyAnalyzer, ErrorAnalyzer

db = SQLiteExporter("./traces.db")

# Cost
cost = CostAnalyzer(db)
print(f"Total cost: ${cost.total_cost():.4f}")
print(f"By model: {cost.cost_by_model()}")

# Latency
lat = LatencyAnalyzer(db)
print(f"P95 latency: {lat.percentiles()['p95']}ms")

# Errors
err = ErrorAnalyzer(db)
print(f"Error rate: {err.error_rate():.1%}")
print(f"Top errors: {err.top_error_types()}")
```

---

## Architecture

```
Your code
    │
    ▼
@trace / tracer.start_trace()      ← Public API
    │
    ▼
Tracer (tracer.py)                 ← Manages trace lifecycle
    │
    ├── Context (context.py)       ← Thread/async-safe active span tracking
    ├── Spans (spans.py)           ← Trace + Span + SpanEvent data models
    └── Exporter                   ← SQLite / JSON / Console
            │
            ▼
        Storage / terminal
            │
            ▼
    FastAPI server (agentrace serve)
            │
            ▼
    Web UI (index.html)
```

### How traces, spans, and exporters fit together

1. `configure()` sets up the global exporter (SQLite by default).
2. `@trace` or `tracer.start_trace()` creates a `Trace` and sets it as the active context.
3. `t.span()` creates child `Span` objects, automatically wired to their parent via `ContextVar`.
4. When the `with` block exits, the span/trace is closed and duration is calculated.
5. The exporter is called with the completed `Trace`, writing it to SQLite/JSON/terminal.
6. `agentrace serve` reads from SQLite and serves the web UI.

---

## Comparison with alternatives

| | agentrace | LangSmith | Langfuse | OpenTelemetry |
|---|---|---|---|---|
| Self-hosted | ✓ | ✗ | Optional | ✓ |
| Open source | ✓ | ✗ | ✓ | ✓ |
| No cloud account | ✓ | ✗ | ✗ | ✓ |
| pip install only | ✓ | ✓ | ✗ | ✗ |
| Built for agents | ✓ | ✓ | ✓ | ✗ |
| Cost tracking | ✓ | ✓ | ✓ | ✗ |

**agentrace is for teams that want observability without a SaaS vendor.** Self-hosted, open-source, no cloud account required. Ideal for production systems where prompt content must stay on-premises.

---

## Development

```bash
git clone https://github.com/agam04/agentrace
cd agentrace
pip install -e ".[dev,all]"
pytest                 # 85 tests, 70% coverage threshold enforced
ruff check src/        # linting
mypy src/agentrace     # type checking
```

---

## Author

**Agam Gupta** — [github.com/agam04](https://github.com/agam04)
