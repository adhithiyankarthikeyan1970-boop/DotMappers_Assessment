"""Pydantic schemas for all MCP tool inputs and structured outputs."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from app.database.models import ApprovalType


class SearchKnowledgeBaseInput(BaseModel):
    """Input schema for read-only tool `search_knowledge_base`."""

    query: str = Field(..., min_length=2, max_length=1000, description="Semantic search query")
    top_k: int = Field(5, ge=1, le=20, description="Number of chunks to return")
    document_filter: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Optional document filename or ID filter",
    )
    subject_filter: Optional[str] = Field(
        default=None,
        max_length=120,
        description="Optional subject tag filter",
    )


class SearchEvidenceMatch(BaseModel):
    """Single retrieved chunk match returned by `search_knowledge_base`."""

    chunk_id: str
    document_id: str
    document_name: str
    page_number: int = Field(..., ge=1)
    section_title: str = ""
    text: str
    score: float = Field(..., ge=0.0, le=1.0)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchKnowledgeBaseOutput(BaseModel):
    """Structured output schema for `search_knowledge_base`."""

    query: str
    total_matches: int
    matches: list[SearchEvidenceMatch] = Field(default_factory=list)
    knowledge_base_empty: bool = False


class GetDocumentSectionInput(BaseModel):
    """Input schema for read-only tool `get_document_section`."""

    document_id: str = Field(..., min_length=1, max_length=200)
    page_number: Optional[int] = Field(default=None, ge=1, le=2000)
    section_id: Optional[str] = Field(default=None, max_length=200)

    @field_validator("document_id")
    @classmethod
    def prevent_path_traversal(cls, value: str) -> str:
        if ".." in value or "/" in value or "\\" in value:
            raise ValueError("Invalid document_id: path separators and '..' are disallowed")
        return value


class GetDocumentSectionOutput(BaseModel):
    """Structured output schema for `get_document_section`."""

    document_id: str
    document_name: str
    page_number: Optional[int] = None
    section_id: Optional[str] = None
    content: str
    chunks: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class RequestHumanApprovalInput(BaseModel):
    """Input schema for write tool `request_human_approval`."""

    workflow_id: str = Field(..., min_length=3, max_length=120)
    approval_type: ApprovalType
    reason: str = Field(..., min_length=5, max_length=2000)
    supporting_details: dict[str, Any] = Field(default_factory=dict)


class RequestHumanApprovalOutput(BaseModel):
    """Structured output schema for `request_human_approval`."""

    approval_id: str
    workflow_id: str
    approval_type: ApprovalType
    status: Literal["PENDING"] = "PENDING"
    created_at: str


class SaveResearchReportInput(BaseModel):
    """Input schema for write tool `save_research_report`."""

    workflow_id: str = Field(..., min_length=3, max_length=120)
    title: str = Field(..., min_length=3, max_length=300)
    report_content: str = Field(..., min_length=20)
    citations: list[dict[str, Any]] = Field(default_factory=list)
    approval_reference: str = Field(..., min_length=3, max_length=120)
    confidence_score: float = Field(0.0, ge=0.0, le=1.0)


class SaveResearchReportOutput(BaseModel):
    """Structured output schema for `save_research_report`."""

    report_id: str
    workflow_id: str
    approval_reference: str
    storage_status: Literal["SAVED"] = "SAVED"
    markdown_path: str
    created_at: str
