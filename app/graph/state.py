"""Typed LangGraph workflow state definition."""

from __future__ import annotations

from typing import Any, Optional, TypedDict

from app.database.models import (
    CriticEvaluation,
    ExecutionTraceEntry,
    FailureSimulationConfig,
    MCPTraceEntry,
    ResearchOutput,
    ResearchPlan,
    ResearchReport,
    WorkflowStatus,
)


class ResearchGraphState(TypedDict, total=False):
    """Typed state passed between LangGraph nodes."""

    workflow_id: str
    research_question: str
    execution_mode: str
    status: str
    confidence_threshold: float
    max_revision_cycles: int
    max_graph_iterations: int
    revision_count: int
    iteration_count: int
    agent_call_count: int
    total_execution_ms: float
    resume_from_node: Optional[str]
    revision_feedback: Optional[str]
    reviewer_comments: Optional[str]
    failure_simulation: dict[str, Any]

    plan: Optional[dict[str, Any]]
    research_output: Optional[dict[str, Any]]
    critic_evaluation: Optional[dict[str, Any]]
    report: Optional[dict[str, Any]]

    discovered_tools: list[dict[str, Any]]
    revision_history: list[dict[str, Any]]
    execution_trace: list[dict[str, Any]]
    mcp_trace: list[dict[str, Any]]

    current_approval_id: Optional[str]
    saved_report_id: Optional[str]
    refusal_message: Optional[str]
    error_message: Optional[str]
    checkpoint_node: Optional[str]
    is_unsupported_refusal: bool
