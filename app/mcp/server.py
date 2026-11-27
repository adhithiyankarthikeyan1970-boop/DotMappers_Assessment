"""Genuine MCP Server implemented with the official MCP Python SDK (Streamable HTTP)."""

from __future__ import annotations

import logging
import sys
from typing import Any, Optional

from mcp.server.fastmcp import FastMCP
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.requests import Request
from starlette.responses import JSONResponse

from app.config import Settings, get_settings
from app.database.db import Database
from app.database.models import ApprovalType
from app.database.repository import ResearchRepository
from app.mcp.schemas import (
    GetDocumentSectionInput,
    GetDocumentSectionOutput,
    RequestHumanApprovalInput,
    RequestHumanApprovalOutput,
    SaveResearchReportInput,
    SaveResearchReportOutput,
    SearchKnowledgeBaseInput,
    SearchKnowledgeBaseOutput,
)
from app.services.approval_service import ApprovalService
from app.services.embeddings import LocalEmbeddingService
from app.services.knowledge_base import KnowledgeBaseService
from app.services.report_service import ReportService

logger = logging.getLogger(__name__)


class MCPServiceContainer:
    """Lazy-initialized backend services backing the MCP server tools."""

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_directories()
        self.db = Database(self.settings.resolved_db_path)
        self.repository = ResearchRepository(self.db)
        self.embedding_service = LocalEmbeddingService(self.settings.embedding_model)
        self.knowledge_base = KnowledgeBaseService(
            documents_dir=self.settings.resolved_documents_dir,
            vector_store_dir=self.settings.resolved_vector_store_dir,
            embedding_service=self.embedding_service,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )
        self.knowledge_base.ensure_indexed()
        self.approval_service = ApprovalService(self.repository)
        self.report_service = ReportService(
            repository=self.repository,
            approval_service=self.approval_service,
            reports_dir=self.settings.resolved_reports_dir,
        )


def create_mcp_server(
    settings: Optional[Settings] = None,
    container: Optional[MCPServiceContainer] = None,
) -> FastMCP:
    """Create and configure the official FastMCP server with read-only and write tools."""
    cfg = settings or get_settings()
    services = container or MCPServiceContainer(cfg)

    mcp = FastMCP(
        name="dotmappers-research-mcp",
        instructions=(
            "MCP server for DOTMappers Assessment A. Provides read-only knowledge base retrieval "
            "tools and gated write tools for human approvals and approved report storage."
        ),
        host=cfg.mcp_host,
        port=cfg.mcp_port,
        streamable_http_path="/mcp",
        json_response=True,
        stateless_http=True,
        transport_security=TransportSecuritySettings(enable_dns_rebinding_protection=False),
    )

    _register_read_tools(mcp, services)
    _register_write_tools(mcp, services)
    _register_health_route(mcp, services)
    return mcp


def _register_read_tools(mcp: FastMCP, services: MCPServiceContainer) -> None:
    """Register strictly read-only MCP tools."""

    @mcp.tool(
        name="search_knowledge_base",
        description=(
            "Search the local AI research knowledge base using semantic vector similarity. "
            "Read-only tool returning matching chunks, document names, page numbers, and scores."
        ),
        annotations=ToolAnnotations(
            title="Search AI Knowledge Base",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def search_knowledge_base(
        query: str,
        top_k: int = 5,
        document_filter: Optional[str] = None,
        subject_filter: Optional[str] = None,
    ) -> dict[str, Any]:
        validated = SearchKnowledgeBaseInput(
            query=query,
            top_k=top_k,
            document_filter=document_filter,
            subject_filter=subject_filter,
        )
        services.knowledge_base.ensure_indexed()
        result: SearchKnowledgeBaseOutput = services.knowledge_base.search(
            query=validated.query,
            top_k=validated.top_k,
            document_filter=validated.document_filter,
            subject_filter=validated.subject_filter,
        )
        return result.model_dump()

    @mcp.tool(
        name="get_document_section",
        description=(
            "Retrieve exact document content and chunk metadata by document_id and optional "
            "page_number or section_id. Read-only tool."
        ),
        annotations=ToolAnnotations(
            title="Get Document Section",
            readOnlyHint=True,
            destructiveHint=False,
            idempotentHint=True,
            openWorldHint=False,
        ),
    )
    def get_document_section(
        document_id: str,
        page_number: Optional[int] = None,
        section_id: Optional[str] = None,
    ) -> dict[str, Any]:
        validated = GetDocumentSectionInput(
            document_id=document_id,
            page_number=page_number,
            section_id=section_id,
        )
        services.knowledge_base.ensure_indexed()
        result: GetDocumentSectionOutput = services.knowledge_base.get_document_section(
            document_id=validated.document_id,
            page_number=validated.page_number,
            section_id=validated.section_id,
        )
        return result.model_dump()


def _register_write_tools(mcp: FastMCP, services: MCPServiceContainer) -> None:
    """Register state-mutating MCP write tools (explicitly separated from read-only tools)."""

    @mcp.tool(
        name="request_human_approval",
        description=(
            "Create a persistent human-in-the-loop approval request in SQLite for a workflow. "
            "Write tool."
        ),
        annotations=ToolAnnotations(
            title="Request Human Approval",
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    )
    def request_human_approval(
        workflow_id: str,
        approval_type: ApprovalType,
        reason: str,
        supporting_details: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        validated = RequestHumanApprovalInput(
            workflow_id=workflow_id,
            approval_type=approval_type,
            reason=reason,
            supporting_details=supporting_details or {},
        )
        approval = services.approval_service.create_approval_request(
            workflow_id=validated.workflow_id,
            approval_type=validated.approval_type,
            reason=validated.reason,
            supporting_details=validated.supporting_details,
        )
        output = RequestHumanApprovalOutput(
            approval_id=approval.approval_id,
            workflow_id=approval.workflow_id,
            approval_type=approval.approval_type,
            status="PENDING",
            created_at=approval.created_at,
        )
        return output.model_dump()

    @mcp.tool(
        name="save_research_report",
        description=(
            "Persist an approved final research report to local storage and SQLite. "
            "Rejects saving if valid human publication approval is missing."
        ),
        annotations=ToolAnnotations(
            title="Save Approved Research Report",
            readOnlyHint=False,
            destructiveHint=False,
            idempotentHint=False,
            openWorldHint=False,
        ),
    )
    def save_research_report(
        workflow_id: str,
        title: str,
        report_content: str,
        citations: list[dict[str, Any]],
        approval_reference: str,
        confidence_score: float = 0.0,
    ) -> dict[str, Any]:
        validated = SaveResearchReportInput(
            workflow_id=workflow_id,
            title=title,
            report_content=report_content,
            citations=citations,
            approval_reference=approval_reference,
            confidence_score=confidence_score,
        )
        saved = services.report_service.save_approved_report(
            workflow_id=validated.workflow_id,
            title=validated.title,
            report_content=validated.report_content,
            citations=validated.citations,
            approval_reference=validated.approval_reference,
            confidence_score=validated.confidence_score,
        )
        output = SaveResearchReportOutput(
            report_id=saved.report_id,
            workflow_id=saved.workflow_id,
            approval_reference=saved.approval_id,
            storage_status="SAVED",
            markdown_path=saved.markdown_path,
            created_at=saved.created_at,
        )
        return output.model_dump()


def _register_health_route(mcp: FastMCP, services: MCPServiceContainer) -> None:
    """Expose HTTP /health endpoint alongside the Streamable HTTP /mcp endpoint."""

    @mcp.custom_route("/health", methods=["GET"])
    async def health_check(_request: Request) -> JSONResponse:
        stats = services.knowledge_base.get_stats()
        return JSONResponse(
            {
                "status": "ok",
                "server": "dotmappers-research-mcp",
                "transport": "streamable-http",
                "tools": [
                    "search_knowledge_base",
                    "get_document_section",
                    "request_human_approval",
                    "save_research_report",
                ],
                "knowledge_base": {
                    "document_count": stats["document_count"],
                    "total_pages": stats["total_pages"],
                    "total_chunks": stats["total_chunks"],
                },
            }
        )


def main() -> None:
    """Run the standalone MCP server over Streamable HTTP."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )
    settings = get_settings()
    mcp = create_mcp_server(settings=settings)
    logger.info(
        "Starting MCP Streamable HTTP server on http://%s:%s/mcp",
        settings.mcp_host,
        settings.mcp_port,
    )
    mcp.run(transport="streamable-http")


if __name__ == "__main__":
    main()
