# agentrace — Technical Project Report

**Date:** April 2026  
**Version:** 0.1.0  
**Status:** Alpha — functional, tested, clean, not yet published to PyPI

---

## What Was Built

A complete Python observability library for AI agent workflows. Every component was written from scratch with no borrowed scaffolding.

### File inventory

| Path | Purpose |
|---|---|
| `src/agentrace/__init__.py` | Public API: `trace`, `configure`, `tracer`, `Tracer`, `AgentraceConfig` |
| `src/agentrace/spans.py` | Data models: `Trace`, `Span`, `SpanEvent`, `SpanType`, `SpanStatus`, `TraceStatus` |
| `src/agentrace/tracer.py` | `Tracer`, `LiveTrace`, `LiveSpan`, `Exporter` protocol, `_NoopExporter` |
| `src/agentrace/context.py` | `ContextVar`-based trace/span stack; thread-safe and asyncio-safe |
| `src/agentrace/decorators.py` | `@trace` decorator; sync and async; nested span promotion |
| `src/agentrace/config.py` | `AgentraceConfig` via pydantic-settings; `AGENTRACE_` env prefix |
| `src/agentrace/_global.py` | Module-level `_tracer` singleton |
| `src/agentrace/exporters/sqlite_exporter.py` | SQLite storage; 3-table schema; stats/latency/cost queries |
| `src/agentrace/exporters/json_exporter.py` | JSON Lines output; one trace per line |
| `src/agentrace/exporters/console_exporter.py` | Rich terminal tree with icons, colour, cost/token summary |
| `src/agentrace/integrations/openai_wrapper.py` | Monkey-patches `openai.chat.completions.create` (sync + async) |
| `src/agentrace/integrations/anthropic_wrapper.py` | Monkey-patches `anthropic.Anthropic.messages.create` (sync + async) |
| `src/agentrace/integrations/langchain_cb.py` | `AgentraceCallbackHandler` — chain, LLM, and tool callbacks |
| `src/agentrace/analyzers/cost_analyzer.py` | `CostAnalyzer`; total, per-model, per-trace; `calculate_cost()` utility |
| `src/agentrace/analyzers/latency_analyzer.py` | `LatencyAnalyzer`; P50/P95/P99; slowest traces and spans |
| `src/agentrace/analyzers/error_analyzer.py` | `ErrorAnalyzer`; error rates, top error types, loop detection |
| `src/agentrace/server/app.py` | FastAPI app; `agentrace serve` CLI entry point |
| `src/agentrace/server/routes.py` | REST API: list/get/delete traces, stats, cost, latency, span tree |
| `src/agentrace/server/templates/index.html` | Single-file web UI; no build step; vanilla JS + Chart.js |
| `pyproject.toml` | hatchling build; optional extras for openai/anthropic/langchain |
| `.github/workflows/ci.yml` | GitHub Actions: Python 3.12, ruff, mypy, pytest |
| `examples/` | Four runnable example scripts |

---

## Quality Metrics

### Tests

```
85 passed, 0 failed
13 warnings (asyncio.iscoroutinefunction deprecation — Python 3.16 future)
Coverage: 77.68% (threshold: 70%)
```

| Test file | Tests |
|---|---|
| `test_analyzers.py` | 14 |
| `test_coverage_boost.py` | 17 |
| `test_decorators.py` | 7 |
| `test_exporters.py` | 13 |
| `test_integrations.py` | 3 |
| `test_server.py` | 13 |
| `test_spans.py` | 10 |
| `test_tracer.py` | 8 |

### Coverage by module

| Module | Coverage |
|---|---|
| `spans.py` | 100% |
| `_global.py` | 100% |
| `analyzers/__init__.py` | 100% |
| `analyzers/error_analyzer.py` | 100% |
| `exporters/__init__.py` | 100% |
| `integrations/__init__.py` | 100% |
| `server/__init__.py` | 100% |
| `context.py` | 95% |
| `decorators.py` | 93% |
| `exporters/sqlite_exporter.py` | 92% |
| `config.py` | 94% |
| `analyzers/latency_analyzer.py` | 97% |
| `exporters/console_exporter.py` | 97% |
| `server/routes.py` | 97% |
| `analyzers/cost_analyzer.py` | 82% |
| `tracer.py` | 88% |
| `exporters/json_exporter.py` | 88% |
| `integrations/langchain_cb.py` | 89% |
| `server/app.py` | 70% |
| `__init__.py` | 69% |
| `integrations/openai_wrapper.py` | 15% |
| `integrations/anthropic_wrapper.py` | 15% |

The low coverage on the OpenAI and Anthropic wrappers is expected: they require live or heavily mocked clients. The integration tests stub the return values, not the full client object. The core library modules are all well-covered.

### Linting and type checking

```
ruff check src/   → All checks passed (0 errors)
mypy src/agentrace --ignore-missing-imports → Success (0 errors, 22 source files)
```

---

## Architecture Decisions

### ContextVar for context propagation

`contextvars.ContextVar` is used instead of `threading.local`. This means spans nest correctly across both threads and asyncio tasks — a coroutine inherits the span stack from wherever it was awaited, not from a shared global. Each `push_span` call creates a new copy of the stack (immutable-list style), so tasks spawned from within a span don't pollute each other.

**Key fix applied:** The `_span_stack` ContextVar was initially given `default=[]`, which made all uninitialised contexts share the same list object (mutation via `append` would be visible across all contexts). The fix removes the default and uses `.get([])` at every call site.

### `@trace` — nested span promotion

If `@trace` is called from inside an existing trace, it creates a child span rather than a new top-level trace. This means you can freely compose traced functions without producing disconnected trace trees. The parent is resolved from `ctx.get_current_span()` at call time.

### Lazy exporter construction

`Tracer._get_exporter()` is lazy: it only builds the SQLite/JSON/Console exporter on the first call, not at import time. This means `configure()` can be called after importing agentrace without a timing race, and tests can swap the exporter without import-order dependencies.

### Exporter protocol

The `Exporter` type is a `@runtime_checkable Protocol` — any object with `export(trace: Trace) -> None` qualifies. No inheritance needed. This makes testing straightforward (pass a list-collecting fake) and makes third-party exporters trivial to implement.

### SQLite schema

Three tables: `traces`, `spans`, `span_events`. Spans reference traces via `trace_id`. Parent-child relationships are stored as `parent_span_id` on each span (flat storage, reconstructed into a tree by the routes layer). Four indexes cover the common query patterns. The exporter uses `INSERT OR REPLACE` (upsert) so repeated exports of the same trace are idempotent.

### Sampling

`Tracer.start_trace()` checks `random.random() > config.sample_rate`. If sampled out, it returns a `LiveTrace` wrapping a `_NoopExporter`, so the calling code is unaware. The `@trace` decorator goes through this path automatically.

---

## Known Issues and Limitations

### 1. Server creates a new SQLiteExporter per request

`get_exporter_dep` in `routes.py` instantiates a new `SQLiteExporter` (and thus opens a new SQLite connection) on every API request. This is wasteful but harmless for local single-user use. For higher-traffic deployments, mount the exporter on `app.state` and share it across requests.

### 2. `asyncio.iscoroutinefunction` deprecation (13 warnings)

`decorators.py:50` uses `asyncio.iscoroutinefunction`. Python 3.12 emits a `DeprecationWarning`; the function will be removed in Python 3.16. The correct alternative is `inspect.iscoroutinefunction`, which has identical behaviour for all practical purposes.

**Fix:**
```python
# decorators.py line 50
import inspect
if inspect.iscoroutinefunction(fn):
```

### 3. OpenAI/Anthropic integration coverage is 15%

The monkey-patch wrappers are only lightly tested because the tests mock at the function level rather than exercising the full patching path with a real (or more faithfully mocked) client. The core tracing logic inside `_trace_openai_call` / `_trace_anthropic_call` is covered; the `patch_openai()` / `unpatch_openai()` lifecycle is not.

### 4. Web UI is single-file HTML with inline Chart.js CDN fetch

The HTML template loads Chart.js from `cdn.jsdelivr.net`. This means the web UI requires internet access. For fully air-gapped deployments, Chart.js would need to be bundled.

### 5. `configure()` is not thread-safe

`set_config()` writes to a module-level global. Calling `configure()` concurrently from multiple threads is unsafe. In practice this is called once at startup, so it's a non-issue, but it's worth noting.

### 6. Not published to PyPI

`pip install agentrace` in the README is aspirational. The package is built and installable locally with `pip install -e .` but has not been published.

---

## What Is Production-Ready

The following are solid and could be shipped as-is:

- **Data models** (`spans.py`) — well-typed, clean dataclasses, all methods covered at 100%
- **Context propagation** (`context.py`) — ContextVar done correctly; immutable stack semantics
- **SQLite exporter** — thread-safe with a per-operation lock; schema is normalized and indexed; upsert is idempotent
- **`@trace` decorator** — handles sync/async, bare/parametrized, nested; input/output capture with truncation
- **Context manager API** — `LiveTrace` / `LiveSpan` with correct `Literal[False]` return types on `__exit__`
- **Cost calculator** — prefix + partial model matching; easy to extend
- **Configuration** — pydantic-settings with env-var override; all fields have sane defaults
- **REST API** — all endpoints return real data; tree reconstruction is correct; pagination works
- **CI config** — ruff + mypy + pytest in a single workflow

## What Needs Work Before Production Use

| Area | Issue | Effort |
|---|---|---|
| `decorators.py:50` | Replace deprecated `asyncio.iscoroutinefunction` with `inspect` | 2 min |
| `server/routes.py` | Share SQLiteExporter instance across requests | 30 min |
| OpenAI/Anthropic tests | Add integration tests with real mock clients | 2–4 hr |
| PyPI release | Set up Trusted Publisher on PyPI and publish | 1 hr |
| Web UI | Bundle Chart.js for offline use | 1 hr |
| `configure()` | Add a lock for thread-safe config swaps | 15 min |

---

## Dependency Surface

Core (always installed):

| Package | Why |
|---|---|
| `fastapi` + `uvicorn` | Web UI server |
| `pydantic` + `pydantic-settings` | Configuration with env-var support |
| `rich` | Terminal span tree rendering |
| `aiosqlite` | Async SQLite (used by FastAPI) |
| `jinja2` + `python-multipart` | FastAPI HTML template support |

Optional (install only what you need):

```bash
pip install agentrace[openai]      # adds openai
pip install agentrace[anthropic]   # adds anthropic
pip install agentrace[langchain]   # adds langchain
pip install agentrace[all]         # everything
```

---

## Summary

agentrace is a working, tested, linted, and type-checked tracing library. The core data model and storage layer are solid. The public API is clean (`trace`, `configure`, `tracer` — that's the whole surface). The test suite has 85 tests at 77.68% coverage. ruff and mypy both pass with zero errors.

The library is ready to be put on GitHub, shown to other engineers, and iterated on. It is not ready to be given to production users without addressing the six issues listed above — particularly the `asyncio.iscoroutinefunction` deprecation and the per-request SQLiteExporter instantiation.
