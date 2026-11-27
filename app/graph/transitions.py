"""Explicit state transition rules and guardrails to prevent invalid transitions and loops."""

from __future__ import annotations

from app.database.models import WorkflowStatus


ALLOWED_TRANSITIONS: dict[WorkflowStatus, set[WorkflowStatus]] = {
    WorkflowStatus.PENDING: {
        WorkflowStatus.PLANNING,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.PLANNING: {
        WorkflowStatus.RESEARCHING,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.RESEARCHING: {
        WorkflowStatus.CRITIQUE,
        WorkflowStatus.PAUSED_HUMAN_REVIEW,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.CRITIQUE: {
        WorkflowStatus.REVISING,
        WorkflowStatus.PAUSED_HUMAN_REVIEW,
        WorkflowStatus.REPORTING,
        WorkflowStatus.REFUSED,
        WorkflowStatus.INSUFFICIENT_EVIDENCE,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.REVISING: {
        WorkflowStatus.RESEARCHING,
        WorkflowStatus.PAUSED_HUMAN_REVIEW,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.PAUSED_HUMAN_REVIEW: {
        WorkflowStatus.RESEARCHING,
        WorkflowStatus.REVISING,
        WorkflowStatus.REPORTING,
        WorkflowStatus.REJECTED,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.REPORTING: {
        WorkflowStatus.PAUSED_PUBLICATION_APPROVAL,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.PAUSED_PUBLICATION_APPROVAL: {
        WorkflowStatus.REPORTING,
        WorkflowStatus.COMPLETED,
        WorkflowStatus.REJECTED,
        WorkflowStatus.FAILED,
    },
    WorkflowStatus.COMPLETED: set(),
    WorkflowStatus.REJECTED: set(),
    WorkflowStatus.REFUSED: set(),
    WorkflowStatus.INSUFFICIENT_EVIDENCE: set(),
    WorkflowStatus.FAILED: {
        WorkflowStatus.PLANNING,
        WorkflowStatus.RESEARCHING,
    },
}


class InvalidTransitionError(RuntimeError):
    """Raised when a workflow attempts an unauthorized state transition."""


def validate_transition(current: WorkflowStatus, target: WorkflowStatus) -> WorkflowStatus:
    """Validate and return target status, or raise InvalidTransitionError."""
    if current == target:
        return target
    allowed = ALLOWED_TRANSITIONS.get(current, set())
    if target not in allowed:
        raise InvalidTransitionError(
            f"Invalid workflow state transition: {current.value} -> {target.value}"
        )
    return target
