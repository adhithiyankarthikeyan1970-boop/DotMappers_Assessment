"""FastAPI API endpoints for workflows, approvals, reports, KB, health, and SSE."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from typing import Any, Optional

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse, Response
from pydantic import BaseModel, Field
from sse_starlette.sse import EventSourceResponse

from app.database.models import (
    ApprovalDecision,
    FailureSimulationConfig,
    WorkflowRecord,
    WorkflowStatus,
)
from app.services.report_service import ReportService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["research-api"])


class StartWorkflowRequest(BaseModel):
    """Request payload to start a new research review workflow."""

    research_question: str = Field(..., min_length=5, max_length=2000)
    confidence_threshold: float = Field(0.70, ge=0.0, le=1.0)
    max_revision_cycles: int = Field(2, ge=0, le=10)
    demo_mode: Optional[bool] = None
    failure_simulation: FailureSimulationConfig = Field(default_factory=FailureSimulationConfig)


class ApprovalDecisionRequest(BaseModel):
    """Request payload for submitting a human reviewer decision."""

    decision: ApprovalDecision
    reviewer_comments: Optional[str] = Field(default=None, max_length=2000)
    auto_resume: bool = True


class IngestKnowledgeBaseRequest(BaseModel):
    """Request payload for re-indexing the local knowledge base."""

    clear_existing: bool = False


def _get_services(request: Request) -> Any:
    return request.app.state.services


@router.get("/health")
async def get_health(request: Request) -> dict[str, Any]:
    """Return live application, Ollama, MCP server, KB, and SQLite health metrics."""
    svc = _get_services(request)
    ollama_health, mcp_health = await asyncio.gather(
        svc.ollama_service.check_health(),
        svc.mcp_client.check_health(),
    )
    kb_stats = svc.knowledge_base.get_stats()
    counts = svc.repository.get_dashboard_counts()
    return {
        "status": "ok",
        "app_name": svc.settings.app_name,
        "demo_mode": svc.settings.demo_mode,
        "mcp_failure_simulation": svc.settings.mcp_failure_simulation,
        "malformed_output_simulation": svc.settings.malformed_output_simulation,
        "ollama": ollama_health,
        "mcp": mcp_health,
        "knowledge_base": {
            "document_count": kb_stats["document_count"],
            "total_pages": kb_stats["total_pages"],
            "total_chunks": kb_stats["total_chunks"],
            "embedding_backend": svc.embedding_service.backend_name,
            "vector_backend": kb_stats.get("vector_backend", "chromadb"),
        },
        "counts": counts,
    }


@router.get("/knowledge-base")
async def get_knowledge_base(request: Request) -> dict[str, Any]:
    """Return indexed knowledge base documents and statistics."""
    svc = _get_services(request)
    return svc.knowledge_base.get_stats()


@router.post("/knowledge-base/ingest")
async def ingest_knowledge_base(
    payload: IngestKnowledgeBaseRequest,
    request: Request,
) -> dict[str, Any]:
    """Re-ingest local documents from data/documents into ChromaDB."""
    svc = _get_services(request)
    result = await asyncio.to_thread(
        svc.knowledge_base.ingest_directory,
        clear_existing=payload.clear_existing,
    )
    await svc.broadcast("kb_updated", result)
    return result


@router.post("/demo/reset")
async def reset_demo_data(request: Request) -> dict[str, Any]:
    """Reset SQLite demo state and re-seed/re-index local demo documents."""
    from scripts.download_kb_sources import seed_local_demo_documents

    svc = _get_services(request)
    svc.repository.reset_demo_data()
    seed_local_demo_documents(svc.settings.resolved_documents_dir)
    ingest_result = await asyncio.to_thread(
        svc.knowledge_base.ingest_directory,
        clear_existing=True,
    )
    await svc.broadcast("demo_reset", {"status": "ok", "knowledge_base": ingest_result})
    return {"status": "ok", "knowledge_base": ingest_result}


@router.get("/mcp/tools")
async def list_mcp_tools(request: Request) -> dict[str, Any]:
    """Perform live MCP tool discovery via the MCP client."""
    svc = _get_services(request)
    try:
        tools = await svc.mcp_client.discover_tools()
        return {"available": True, "tools": tools}
    except Exception as exc:
        return {"available": False, "tools": [], "error": str(exc)}


@router.post("/workflows")
async def start_workflow(
    payload: StartWorkflowRequest,
    request: Request,
) -> dict[str, Any]:
    """Create a persisted workflow and start LangGraph execution asynchronously."""
    svc = _get_services(request)
    workflow_id = f"wf_{uuid.uuid4().hex[:10]}"
    use_demo = svc.settings.demo_mode if payload.demo_mode is None else payload.demo_mode
    sim_cfg = payload.failure_simulation.model_copy()
    if not sim_cfg.enabled:
        sim_cfg.simulate_mcp_timeout = False
        sim_cfg.simulate_malformed_mcp_response = False
        sim_cfg.simulate_malformed_agent_output = False
        sim_cfg.simulate_ollama_failure = False
        if svc.settings.mcp_failure_simulation:
            sim_cfg.enabled = True
            sim_cfg.simulate_mcp_timeout = True
        if svc.settings.malformed_output_simulation:
            sim_cfg.enabled = True
            sim_cfg.simulate_malformed_agent_output = True

    record = WorkflowRecord(
        workflow_id=workflow_id,
        research_question=payload.research_question.strip(),
        execution_mode="demo" if use_demo else "real",
        status=WorkflowStatus.PENDING,
        confidence_threshold=payload.confidence_threshold,
        max_revision_cycles=payload.max_revision_cycles,
        failure_simulation=sim_cfg,
    )
    svc.repository.save_workflow(record)
    await svc.broadcast(
        "workflow_created",
        {"workflow_id": workflow_id, "status": record.status.value},
    )

    task = asyncio.create_task(svc.run_workflow_background(record))
    svc.background_tasks.add(task)
    task.add_done_callback(svc.background_tasks.discard)

    return {"workflow_id": workflow_id, "status": record.status.value, "workflow": record.model_dump()}


@router.get("/workflows")
async def list_workflows(request: Request, limit: int = Query(50, ge=1, le=200)) -> dict[str, Any]:
    """List persisted workflows ordered newest first."""
    svc = _get_services(request)
    workflows = svc.repository.list_workflows(limit=limit)
    return {"workflows": [w.model_dump() for w in workflows]}


@router.get("/workflows/{workflow_id}")
async def get_workflow(workflow_id: str, request: Request) -> dict[str, Any]:
    """Return full workflow details including plan, evidence, critic, report, and traces."""
    svc = _get_services(request)
    workflow = svc.repository.get_workflow(workflow_id)
    if workflow is None:
        raise HTTPException(status_code=404, detail=f"Workflow not found: {workflow_id}")
    approvals = svc.repository.list_approvals(workflow_id=workflow_id)
    return {
        "workflow": workflow.model_dump(),
        "approvals": [a.model_dump() for a in approvals],
    }


@router.post("/workflows/{workflow_id}/resume")
async def resume_workflow(workflow_id: str, request: Request) -> dict[str, Any]:
    """Resume a paused workflow from its saved SQLite checkpoint."""
    svc = _get_services(request)
    try:
        updated = await svc.orchestrator.resume_workflow(workflow_id)
        return {"workflow": updated.model_dump()}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/approvals")
async def list_approvals(
    request: Request,
    status: Optional[ApprovalDecision] = None,
    workflow_id: Optional[str] = None,
) -> dict[str, Any]:
    """List human approval requests."""
    svc = _get_services(request)
    approvals = svc.repository.list_approvals(status=status, workflow_id=workflow_id)
    return {"approvals": [a.model_dump() for a in approvals]}


@router.post("/approvals/{approval_id}/decide")
async def decide_approval(
    approval_id: str,
    payload: ApprovalDecisionRequest,
    request: Request,
) -> dict[str, Any]:
    """Submit APPROVE, REJECT, or REQUEST_CHANGES for a pending approval and optionally resume."""
    svc = _get_services(request)
    try:
        updated_approval = svc.approval_service.submit_decision(
            approval_id=approval_id,
            decision=payload.decision,
            reviewer_comments=payload.reviewer_comments,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    await svc.broadcast(
        "approval_decided",
        {
            "approval_id": updated_approval.approval_id,
            "workflow_id": updated_approval.workflow_id,
            "decision": updated_approval.status.value,
        },
    )

    workflow_data = None
    if payload.auto_resume:
        # Clear one-shot failure simulations on human resume if requested changes/approve
        wf = svc.repository.get_workflow(updated_approval.workflow_id)
        if wf and payload.decision in {ApprovalDecision.APPROVE, ApprovalDecision.REQUEST_CHANGES}:
            if wf.failure_simulation.enabled and (
                wf.failure_simulation.simulate_mcp_timeout
                or wf.failure_simulation.simulate_malformed_mcp_response
            ):
                wf.failure_simulation.simulate_mcp_timeout = False
                wf.failure_simulation.simulate_malformed_mcp_response = False
                svc.repository.save_workflow(wf)
        resumed = await svc.orchestrator.resume_workflow(updated_approval.workflow_id)
        workflow_data = resumed.model_dump()

    return {"approval": updated_approval.model_dump(), "workflow": workflow_data}


@router.get("/reports")
async def list_reports(request: Request) -> dict[str, Any]:
    """List all explicitly approved and saved research reports."""
    svc = _get_services(request)
    reports = svc.repository.list_reports()
    return {"reports": [r.model_dump() for r in reports]}


@router.get("/reports/{report_id}")
async def get_report(report_id: str, request: Request) -> dict[str, Any]:
    """Get a single saved research report."""
    svc = _get_services(request)
    report = svc.repository.get_report(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Report not found: {report_id}")
    return {"report": report.model_dump()}


@router.get("/reports/{report_id}/download")
async def download_report(
    report_id: str,
    request: Request,
    format: str = Query("md", pattern="^(md|pdf)$"),
) -> Response:
    """Download an approved research report as Markdown or PDF."""
    svc = _get_services(request)
    report = svc.repository.get_report(report_id)
    if report is None:
        raise HTTPException(status_code=404, detail=f"Report not found: {report_id}")

    if format == "pdf":
        pdf_bytes = ReportService.export_pdf_bytes(report)
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{report_id}.pdf"'},
        )

    return PlainTextResponse(
        content=report.markdown_content,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{report_id}.md"'},
    )


@router.get("/events")
async def stream_events(request: Request) -> EventSourceResponse:
    """Server-Sent Events stream for real-time dashboard and execution updates."""
    svc = _get_services(request)
    queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=100)
    svc.sse_subscribers.add(queue)

    async def event_generator():
        try:
            yield {"event": "connected", "data": json.dumps({"status": "connected"})}
            while True:
                if await request.is_disconnected():
                    break
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=15.0)
                    yield {"event": event["event"], "data": json.dumps(event["data"])}
                except asyncio.TimeoutError:
                    yield {"event": "heartbeat", "data": json.dumps({"ok": True})}
        finally:
            svc.sse_subscribers.discard(queue)

    return EventSourceResponse(event_generator())
