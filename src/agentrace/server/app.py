"""FastAPI application and CLI entry-point for ``agentrace serve``."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse


def create_app(db_path: str = "./agentrace.db") -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        db_path: Path to the SQLite database to serve.

    Returns:
        Configured :class:`fastapi.FastAPI` instance.
    """
    app = FastAPI(
        title="agentrace",
        description="AI Agent Tracing & Observability",
        version="0.1.0",
    )

    from agentrace.exporters.sqlite_exporter import SQLiteExporter

    app.state.db_path = db_path
    app.state.exporter = SQLiteExporter(db_path=db_path)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Inject request into route handlers via middleware
    # Patch route handlers to receive the request object
    from fastapi import APIRouter

    from agentrace.server import routes as _routes
    api_router = APIRouter(prefix="/api")

    @api_router.get("/traces")
    def list_traces(
        request: Request,
        limit: int = 50,
        offset: int = 0,
    ) -> Any:
        return _routes.list_traces(limit=limit, offset=offset, request=request)

    @api_router.get("/traces/{trace_id}/tree")
    def get_trace_tree(trace_id: str, request: Request) -> Any:
        return _routes.get_trace_tree(trace_id=trace_id, request=request)

    @api_router.get("/traces/{trace_id}")
    def get_trace(trace_id: str, request: Request) -> Any:
        return _routes.get_trace(trace_id=trace_id, request=request)

    @api_router.get("/stats/cost")
    def get_cost_stats(request: Request) -> Any:
        return _routes.get_cost_stats(request=request)

    @api_router.get("/stats/latency")
    def get_latency_stats(request: Request) -> Any:
        return _routes.get_latency_stats(request=request)

    @api_router.get("/stats")
    def get_stats(request: Request) -> Any:
        return _routes.get_stats(request=request)

    @api_router.delete("/traces/{trace_id}")
    def delete_trace(trace_id: str, request: Request) -> Any:
        return _routes.delete_trace(trace_id=trace_id, request=request)

    app.include_router(api_router)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        template_path = Path(__file__).parent / "templates" / "index.html"
        return template_path.read_text(encoding="utf-8")

    return app


def cli() -> None:
    """Entry-point for the ``agentrace serve`` CLI command."""
    parser = argparse.ArgumentParser(
        description="agentrace — AI Agent Tracing & Observability"
    )
    subparsers = parser.add_subparsers(dest="command")

    serve_parser = subparsers.add_parser("serve", help="Launch the trace viewer web UI")
    serve_parser.add_argument(
        "--port", type=int, default=8585, help="Port to listen on (default: 8585)"
    )
    serve_parser.add_argument(
        "--db",
        default="./agentrace.db",
        help="Path to the SQLite database (default: ./agentrace.db)",
    )
    serve_parser.add_argument(
        "--host", default="127.0.0.1", help="Host to bind to (default: 127.0.0.1)"
    )

    args = parser.parse_args()

    if args.command == "serve":
        import uvicorn
        from rich.console import Console

        console = Console()
        console.print("\n[bold green]agentrace[/] trace viewer")
        console.print(f"  Database: [cyan]{args.db}[/]")
        console.print(f"  URL:      [cyan]http://{args.host}:{args.port}[/]\n")

        app = create_app(db_path=args.db)
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    else:
        parser.print_help()


if __name__ == "__main__":
    cli()
