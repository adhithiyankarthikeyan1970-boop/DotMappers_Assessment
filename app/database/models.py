"""Pydantic domain models for workflows, agents, approvals, reports, and traces."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _coerce_str_list(value: Any) -> list[str]:
    """Normalize common 3B LLM list quirks ('None', null, or scalar string) into list[str]."""
    if value is None:
        return []
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped.lower() in {"none", "null", "n/a", "nil"}:
            return []
        return [stripped]
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            s = str(item).strip()
            if s and s.lower() not in {"none", "null"}:
                out.append(s)
        return out
    return [str(value)]


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


class WorkflowStatus(str, Enum):
    """Explicit workflow lifecycle states."""

    PENDING = "PENDING"
    PLANNING = "PLANNING"
    RESEARCHING = "RESEARCHING"
    CRITIQUE = "CRITIQUE"
    REVISING = "REVISING"
    PAUSED_HUMAN_REVIEW = "PAUSED_HUMAN_REVIEW"
    REPORTING = "REPORTING"
    PAUSED_PUBLICATION_APPROVAL = "PAUSED_PUBLICATION_APPROVAL"
    COMPLETED = "COMPLETED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"
    REFUSED = "REFUSED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class ApprovalType(str, Enum):
    """Supported human-in-the-loop approval gates."""

    HUMAN_REVIEW = "HUMAN_REVIEW"
    PUBLICATION_APPROVAL = "PUBLICATION_APPROVAL"


class ApprovalDecision(str, Enum):
    """Reviewer decision states."""

    PENDING = "PENDING"
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    REQUEST_CHANGES = "REQUEST_CHANGES"


class CriticDecision(str, Enum):
    """Critic evaluation routing decisions."""

    PASS = "PASS"
    REVISE = "REVISE"
    HUMAN_REVIEW = "HUMAN_REVIEW"


class FailureSimulationConfig(BaseModel):
    """Toggleable failure simulation flags for reliability testing."""

    enabled: bool = False
    simulate_mcp_timeout: bool = False
    simulate_malformed_mcp_response: bool = False
    simulate_malformed_agent_output: bool = False
    simulate_ollama_failure: bool = False


class ResearchPlan(BaseModel):
    """Validated structured output from the Planner Agent."""

    research_question: str = Field(..., min_length=3)
    objectives: list[str] = Field(default_factory=list)
    subtasks: list[str] = Field(default_factory=list)
    selected_tools: list[str] = Field(default_factory=list)
    completion_criteria: list[str] = Field(default_factory=list)
    expected_sources: list[str] = Field(default_factory=list)
    evidence_requirements: list[str] = Field(default_factory=list)

    @field_validator(
        "objectives",
        "subtasks",
        "selected_tools",
        "completion_criteria",
        "expected_sources",
        "evidence_requirements",
        mode="before",
    )
    @classmethod
    def normalize_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class EvidenceClaim(BaseModel):
    """A grounded research claim backed by a cited knowledge base chunk."""

    claim: str = Field(..., min_length=3)
    supporting_evidence: str = Field(..., min_length=3)
    document_name: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    chunk_id: str = Field(..., min_length=1)
    confidence_score: float = Field(0.75, ge=0.0, le=1.0)


class ResearchOutput(BaseModel):
    """Validated structured output from the Research Agent."""

    claims: list[EvidenceClaim] = Field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    contradictions_noted: list[str] = Field(default_factory=list)
    overall_confidence: float = Field(0.0, ge=0.0, le=1.0)
    summary: str = ""

    @field_validator("missing_evidence", "contradictions_noted", mode="before")
    @classmethod
    def normalize_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class CriticEvaluation(BaseModel):
    """Validated structured output from the Critic Agent."""

    decision: CriticDecision
    confidence_score: float = Field(0.70, ge=0.0, le=1.0)
    verified_claims: list[str] = Field(default_factory=list)
    fabricated_citations: list[str] = Field(default_factory=list)
    unsupported_conclusions: list[str] = Field(default_factory=list)
    contradictions: list[str] = Field(default_factory=list)
    feedback: str = ""
    requires_human_approval: bool = False
    approval_reason: Optional[str] = None

    @field_validator("decision", mode="before")
    @classmethod
    def normalize_decision(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().upper().replace(" ", "_")
        return v

    @field_validator(
        "verified_claims",
        "fabricated_citations",
        "unsupported_conclusions",
        "contradictions",
        mode="before",
    )
    @classmethod
    def normalize_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class ResearchReport(BaseModel):
    """Validated structured research brief generated by the Report Agent."""

    title: str
    executive_summary: str
    research_objectives: list[str] = Field(default_factory=list)
    methodology: str
    findings: list[str] = Field(default_factory=list)
    evidence_and_citations: list[EvidenceClaim] = Field(default_factory=list)
    confidence_levels: dict[str, Any] = Field(default_factory=dict)
    contradictory_findings: list[str] = Field(default_factory=list)
    unresolved_questions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    conclusion: str = ""
    markdown_content: str = ""

    @field_validator(
        "research_objectives",
        "findings",
        "contradictory_findings",
        "unresolved_questions",
        "limitations",
        mode="before",
    )
    @classmethod
    def normalize_lists(cls, v: Any) -> list[str]:
        return _coerce_str_list(v)


class ExecutionTraceEntry(BaseModel):
    """Single workflow or agent execution event."""

    timestamp: str = Field(default_factory=utc_now_iso)
    step: str
    agent: str
    status: str
    message: str
    duration_ms: Optional[float] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class MCPTraceEntry(BaseModel):
    """Single MCP tool invocation audit entry."""

    timestamp: str = Field(default_factory=utc_now_iso)
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    status: str
    attempts: int = 1
    duration_ms: float = 0.0
    error: Optional[str] = None
    result_preview: Optional[str] = None


class ApprovalRecord(BaseModel):
    """Persistent human approval request and decision record."""

    approval_id: str
    workflow_id: str
    approval_type: ApprovalType
    status: ApprovalDecision = ApprovalDecision.PENDING
    reason: str
    supporting_details: dict[str, Any] = Field(default_factory=dict)
    reviewer_comments: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    decided_at: Optional[str] = None


class SavedReportRecord(BaseModel):
    """Metadata for an explicitly approved and saved final report."""

    report_id: str
    workflow_id: str
    title: str
    approval_id: str
    markdown_path: str
    markdown_content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    confidence_score: float = 0.0
    created_at: str = Field(default_factory=utc_now_iso)


class WorkflowRecord(BaseModel):
    """Full persisted workflow state record stored in SQLite."""

    workflow_id: str
    research_question: str
    execution_mode: Literal["demo", "real"] = "demo"
    status: WorkflowStatus = WorkflowStatus.PENDING
    confidence_threshold: float = 0.70
    max_revision_cycles: int = 2
    revision_count: int = 0
    iteration_count: int = 0
    agent_call_count: int = 0
    total_execution_ms: float = 0.0
    failure_simulation: FailureSimulationConfig = Field(default_factory=FailureSimulationConfig)
    plan: Optional[ResearchPlan] = None
    research_output: Optional[ResearchOutput] = None
    critic_evaluation: Optional[CriticEvaluation] = None
    report: Optional[ResearchReport] = None
    revision_history: list[dict[str, Any]] = Field(default_factory=list)
    execution_trace: list[ExecutionTraceEntry] = Field(default_factory=list)
    mcp_trace: list[MCPTraceEntry] = Field(default_factory=list)
    discovered_tools: list[dict[str, Any]] = Field(default_factory=list)
    current_approval_id: Optional[str] = None
    saved_report_id: Optional[str] = None
    refusal_message: Optional[str] = None
    error_message: Optional[str] = None
    checkpoint_node: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
