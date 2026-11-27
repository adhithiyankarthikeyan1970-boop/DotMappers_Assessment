"""Repository layer for persisting and querying workflows, approvals, and reports in SQLite."""

from __future__ import annotations

import json
from typing import Optional

from app.database.db import Database
from app.database.models import (
    ApprovalDecision,
    ApprovalRecord,
    ApprovalType,
    SavedReportRecord,
    WorkflowRecord,
    WorkflowStatus,
    utc_now_iso,
)


class ResearchRepository:
    """Data access object for workflow state, approvals, and saved reports."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Workflows
    # ------------------------------------------------------------------
    def save_workflow(self, workflow: WorkflowRecord) -> WorkflowRecord:
        """Insert or update a full workflow record."""
        workflow.updated_at = utc_now_iso()
        state_json = workflow.model_dump_json()

        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO workflows (
                    workflow_id, research_question, status, confidence_threshold,
                    max_revision_cycles, revision_count, iteration_count,
                    agent_call_count, total_execution_ms, state_json,
                    checkpoint_node, current_approval_id, saved_report_id,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workflow_id) DO UPDATE SET
                    research_question = excluded.research_question,
                    status = excluded.status,
                    confidence_threshold = excluded.confidence_threshold,
                    max_revision_cycles = excluded.max_revision_cycles,
                    revision_count = excluded.revision_count,
                    iteration_count = excluded.iteration_count,
                    agent_call_count = excluded.agent_call_count,
                    total_execution_ms = excluded.total_execution_ms,
                    state_json = excluded.state_json,
                    checkpoint_node = excluded.checkpoint_node,
                    current_approval_id = excluded.current_approval_id,
                    saved_report_id = excluded.saved_report_id,
                    updated_at = excluded.updated_at
                """,
                (
                    workflow.workflow_id,
                    workflow.research_question,
                    workflow.status.value,
                    workflow.confidence_threshold,
                    workflow.max_revision_cycles,
                    workflow.revision_count,
                    workflow.iteration_count,
                    workflow.agent_call_count,
                    workflow.total_execution_ms,
                    state_json,
                    workflow.checkpoint_node,
                    workflow.current_approval_id,
                    workflow.saved_report_id,
                    workflow.created_at,
                    workflow.updated_at,
                ),
            )
        return workflow

    def get_workflow(self, workflow_id: str) -> Optional[WorkflowRecord]:
        """Fetch a single workflow record by ID."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT state_json FROM workflows WHERE workflow_id = ?",
                (workflow_id,),
            ).fetchone()
        if not row:
            return None
        return WorkflowRecord.model_validate_json(row["state_json"])

    def list_workflows(self, limit: int = 100) -> list[WorkflowRecord]:
        """Return workflows ordered by most recently updated."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT state_json FROM workflows ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [WorkflowRecord.model_validate_json(row["state_json"]) for row in rows]

    def count_workflows_by_status(self) -> dict[str, int]:
        """Aggregate workflow counts grouped by status."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM workflows GROUP BY status"
            ).fetchall()
        return {row["status"]: int(row["cnt"]) for row in rows}

    # ------------------------------------------------------------------
    # Approvals
    # ------------------------------------------------------------------
    def create_approval(self, approval: ApprovalRecord) -> ApprovalRecord:
        """Persist a new human approval request."""
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO approvals (
                    approval_id, workflow_id, approval_type, status,
                    reason, supporting_details_json, reviewer_comments,
                    created_at, decided_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    approval.approval_id,
                    approval.workflow_id,
                    approval.approval_type.value,
                    approval.status.value,
                    approval.reason,
                    json.dumps(approval.supporting_details),
                    approval.reviewer_comments,
                    approval.created_at,
                    approval.decided_at,
                ),
            )
        return approval

    def get_approval(self, approval_id: str) -> Optional[ApprovalRecord]:
        """Fetch an approval request by ID."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_approval(row)

    def list_approvals(
        self,
        status: Optional[ApprovalDecision] = None,
        workflow_id: Optional[str] = None,
    ) -> list[ApprovalRecord]:
        """List approval requests with optional status and workflow filters."""
        query = "SELECT * FROM approvals WHERE 1=1"
        params: list[object] = []
        if status is not None:
            query += " AND status = ?"
            params.append(status.value)
        if workflow_id is not None:
            query += " AND workflow_id = ?"
            params.append(workflow_id)
        query += " ORDER BY created_at DESC"

        with self.db.connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_approval(row) for row in rows]

    def update_approval_decision(
        self,
        approval_id: str,
        decision: ApprovalDecision,
        reviewer_comments: Optional[str] = None,
    ) -> Optional[ApprovalRecord]:
        """Record a reviewer's decision and comments."""
        decided_at = utc_now_iso()
        with self.db.connect() as conn:
            conn.execute(
                """
                UPDATE approvals
                SET status = ?, reviewer_comments = ?, decided_at = ?
                WHERE approval_id = ?
                """,
                (decision.value, reviewer_comments, decided_at, approval_id),
            )
        return self.get_approval(approval_id)

    def has_approved_publication(self, workflow_id: str, approval_id: str) -> bool:
        """Verify that a valid APPROVE decision exists for publication."""
        with self.db.connect() as conn:
            row = conn.execute(
                """
                SELECT status, approval_type FROM approvals
                WHERE approval_id = ? AND workflow_id = ?
                """,
                (approval_id, workflow_id),
            ).fetchone()
        if not row:
            return False
        return (
            row["status"] == ApprovalDecision.APPROVE.value
            and row["approval_type"] == ApprovalType.PUBLICATION_APPROVAL.value
        )

    @staticmethod
    def _row_to_approval(row: object) -> ApprovalRecord:
        return ApprovalRecord(
            approval_id=row["approval_id"],
            workflow_id=row["workflow_id"],
            approval_type=ApprovalType(row["approval_type"]),
            status=ApprovalDecision(row["status"]),
            reason=row["reason"],
            supporting_details=json.loads(row["supporting_details_json"]),
            reviewer_comments=row["reviewer_comments"],
            created_at=row["created_at"],
            decided_at=row["decided_at"],
        )

    # ------------------------------------------------------------------
    # Reports
    # ------------------------------------------------------------------
    def save_report(self, report: SavedReportRecord) -> SavedReportRecord:
        """Persist an approved research report record."""
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO reports (
                    report_id, workflow_id, title, approval_id,
                    markdown_path, markdown_content, citations_json,
                    confidence_score, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(report_id) DO UPDATE SET
                    title = excluded.title,
                    markdown_path = excluded.markdown_path,
                    markdown_content = excluded.markdown_content,
                    citations_json = excluded.citations_json,
                    confidence_score = excluded.confidence_score
                """,
                (
                    report.report_id,
                    report.workflow_id,
                    report.title,
                    report.approval_id,
                    report.markdown_path,
                    report.markdown_content,
                    json.dumps(report.citations),
                    report.confidence_score,
                    report.created_at,
                ),
            )
        return report

    def get_report(self, report_id: str) -> Optional[SavedReportRecord]:
        """Fetch a saved report by ID."""
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM reports WHERE report_id = ?",
                (report_id,),
            ).fetchone()
        if not row:
            return None
        return self._row_to_report(row)

    def list_reports(self) -> list[SavedReportRecord]:
        """List all saved reports ordered newest first."""
        with self.db.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reports ORDER BY created_at DESC"
            ).fetchall()
        return [self._row_to_report(row) for row in rows]

    @staticmethod
    def _row_to_report(row: object) -> SavedReportRecord:
        return SavedReportRecord(
            report_id=row["report_id"],
            workflow_id=row["workflow_id"],
            title=row["title"],
            approval_id=row["approval_id"],
            markdown_path=row["markdown_path"],
            markdown_content=row["markdown_content"],
            citations=json.loads(row["citations_json"]),
            confidence_score=float(row["confidence_score"]),
            created_at=row["created_at"],
        )

    def get_dashboard_counts(self) -> dict[str, int]:
        """Return live SQLite counts for dashboard summary cards."""
        with self.db.connect() as conn:
            active_statuses = (
                WorkflowStatus.PENDING.value,
                WorkflowStatus.PLANNING.value,
                WorkflowStatus.RESEARCHING.value,
                WorkflowStatus.CRITIQUE.value,
                WorkflowStatus.REVISING.value,
                WorkflowStatus.REPORTING.value,
            )
            placeholders = ",".join("?" for _ in active_statuses)
            active_workflows = conn.execute(
                f"SELECT COUNT(*) FROM workflows WHERE status IN ({placeholders})",
                active_statuses,
            ).fetchone()[0]
            pending_approvals = conn.execute(
                "SELECT COUNT(*) FROM approvals WHERE status = ?",
                (ApprovalDecision.PENDING.value,),
            ).fetchone()[0]
            completed_reports = conn.execute(
                "SELECT COUNT(*) FROM reports"
            ).fetchone()[0]
            total_workflows = conn.execute(
                "SELECT COUNT(*) FROM workflows"
            ).fetchone()[0]
        return {
            "active_workflows": int(active_workflows),
            "pending_approvals": int(pending_approvals),
            "completed_reports": int(completed_reports),
            "total_workflows": int(total_workflows),
        }

    def reset_demo_data(self) -> None:
        """Clear persisted workflows, approvals, and reports for a clean demo reset."""
        with self.db.connect() as conn:
            conn.execute("DELETE FROM reports")
            conn.execute("DELETE FROM approvals")
            conn.execute("DELETE FROM workflows")
