"""Persistent Human-in-the-Loop approval management service."""

from __future__ import annotations

import uuid
from typing import Any, Optional

from app.database.models import (
    ApprovalDecision,
    ApprovalRecord,
    ApprovalType,
    utc_now_iso,
)
from app.database.repository import ResearchRepository


class ApprovalService:
    """Manages approval requests, reviewer decisions, and publication gates."""

    def __init__(self, repository: ResearchRepository) -> None:
        self.repository = repository

    def create_approval_request(
        self,
        workflow_id: str,
        approval_type: ApprovalType,
        reason: str,
        supporting_details: Optional[dict[str, Any]] = None,
    ) -> ApprovalRecord:
        """Create and persist a pending human approval request."""
        approval = ApprovalRecord(
            approval_id=f"apr_{uuid.uuid4().hex[:12]}",
            workflow_id=workflow_id,
            approval_type=approval_type,
            status=ApprovalDecision.PENDING,
            reason=reason,
            supporting_details=supporting_details or {},
            created_at=utc_now_iso(),
        )
        return self.repository.create_approval(approval)

    def submit_decision(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        reviewer_comments: Optional[str] = None,
    ) -> ApprovalRecord:
        """Record an explicit human reviewer decision (APPROVE, REJECT, REQUEST_CHANGES)."""
        if decision == ApprovalDecision.PENDING:
            raise ValueError("Reviewer decision cannot be set back to PENDING")

        existing = self.repository.get_approval(approval_id)
        if existing is None:
            raise KeyError(f"Approval request not found: {approval_id}")
        if existing.status != ApprovalDecision.PENDING:
            raise ValueError(
                f"Approval request {approval_id} already decided as {existing.status.value}"
            )

        updated = self.repository.update_approval_decision(
            approval_id=approval_id,
            decision=decision,
            reviewer_comments=reviewer_comments,
        )
        if updated is None:
            raise RuntimeError(f"Failed to update approval {approval_id}")
        return updated

    def is_publication_approved(self, workflow_id: str, approval_id: str) -> bool:
        """Return True strictly when an explicit APPROVE publication decision exists."""
        if not workflow_id or not approval_id:
            return False
        return self.repository.has_approved_publication(workflow_id, approval_id)
