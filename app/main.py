"""FastAPI main application entrypoint, service container, and UI serving."""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import router as api_router
from app.config import PROJECT_ROOT, Settings, get_settings
from app.database.db import Database
from app.database.models import WorkflowRecord
from app.database.repository import ResearchRepository
from app.graph.workflow import WorkflowOrchestrator
from app.mcp.client import ResearchMCPClient
from app.services.approval_service import ApprovalService
from app.services.embeddings import LocalEmbeddingService
from app.services.knowledge_base import KnowledgeBaseService
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)


class AppServices:
    """Application-wide service registry attached to `app.state.services`."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()

        self.db = Database(self.settings.resolved_db_path)
        self.repository = ResearchRepository(self.db)
        self.approval_service = ApprovalService(self.repository)
        self.embedding_service = LocalEmbeddingService(self.settings.embedding_model)
        self.knowledge_base = KnowledgeBaseService(
            documents_dir=self.settings.resolved_documents_dir,
            vector_store_dir=self.settings.resolved_vector_store_dir,
            embedding_service=self.embedding_service,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.ollama_service = OllamaService(
            base_url=self.settings.ollama_base_url,
            model=self.settings.ollama_model,
            fallback_models=self.settings.ollama_fallback_models,
            timeout_seconds=self.settings.ollama_timeout_seconds,
            temperature=self.settings.ollama_temperature,
        )
        self.mcp_client = ResearchMCPClient(
            server_url=self.settings.effective_mcp_url,
            timeout_seconds=self.settings.mcp_timeout_seconds,
            max_retries=self.settings.mcp_max_retries,
            retry_base_delay=self.settings.mcp_retry_base_delay,
        )
        self.sse_subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self.background_tasks: set[asyncio.Task[Any]] = set()
        self.orchestrator = WorkflowOrchestrator(
            settings=self.settings,
            repository=self.repository,
            approval_service=self.approval_service,
            mcp_client=self.mcp_client,
            ollama_service=self.ollama_service,
            event_callback=self.broadcast,
        )

    async def broadcast(self, event_name: str, data: dict[str, Any]) -> None:
        """Push real-time events to all connected SSE clients."""
        dead: list[asyncio.Queue[dict[str, Any]]] = []
        for queue in self.sse_subscribers:
            try:
                queue.put_nowait({"event": event_name, "data": data})
            except asyncio.QueueFull:
                dead.append(queue)
        for q in dead:
            self.sse_subscribers.discard(q)

    async def run_workflow_background(self, record: WorkflowRecord) -> None:
        """Execute a workflow in the background with safe exception trapping."""
        try:
            await self.orchestrator.run_new_workflow(record)
        except Exception as exc:
            logger.exception("Unhandled error running workflow %s", record.workflow_id)
            latest = self.repository.get_workflow(record.workflow_id) or record
            latest.error_message = str(exc)
            self.repository.save_workflow(latest)
            await self.broadcast(
                "workflow_error",
                {"workflow_id": record.workflow_id, "error": str(exc)},
            )


def create_app(settings: Optional[Settings] = None) -> FastAPI:
    """Construct the FastAPI application with lifespan initialization."""
    cfg = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(
            level=getattr(logging, cfg.log_level.upper(), logging.INFO),
            format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        )
        services = AppServices(cfg)
        # Ensure KB is indexed lazily at startup if documents exist
        try:
            await asyncio.to_thread(services.knowledge_base.ensure_indexed)
        except Exception as exc:
            logger.warning("Knowledge base startup indexing deferred: %s", exc)
        app.state.services = services
        yield
        for task in list(services.background_tasks):
            task.cancel()

    app = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        lifespan=lifespan,
    )

    static_dir = PROJECT_ROOT / "app" / "static"
    templates_dir = PROJECT_ROOT / "app" / "templates"
    static_dir.mkdir(parents=True, exist_ok=True)
    templates_dir.mkdir(parents=True, exist_ok=True)

    app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")
    templates = Jinja2Templates(directory=str(templates_dir))
    app.include_router(api_router)

    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request) -> HTMLResponse:
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={"app_name": cfg.app_name},
        )

    return app


app = create_app()
