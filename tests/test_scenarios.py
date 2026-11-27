"""End-to-end tests covering all 5 mandatory Assessment A scenarios, restart recovery, and FastAPI."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.database.models import (
    ApprovalDecision,
    FailureSimulationConfig,
    WorkflowRecord,
    WorkflowStatus,
)
from app.graph.workflow import WorkflowOrchestrator
from app.main import AppServices, create_app
from tests.conftest import StubOllamaService


def _make_orchestrator(test_env, mode: str = "normal") -> WorkflowOrchestrator:
    return WorkflowOrchestrator(
        settings=test_env["settings"],
        repository=test_env["repository"],
        approval_service=test_env["approval_service"],
        mcp_client=test_env["mcp_client"],
        ollama_service=StubOllamaService(mode=mode),
    )


@pytest.mark.asyncio
async def test_1_normal_research_and_publication_approval_flow(test_env):
    """TEST 1: Normal research -> Critic PASS -> Report -> Publication Approval -> Save via MCP."""
    orch = _make_orchestrator(test_env, mode="normal")
    record = WorkflowRecord(
        workflow_id="wf_test1_normal",
        research_question="How does Retrieval-Augmented Generation reduce hallucinations?",
        execution_mode="real",
    )
    paused = await orch.run_new_workflow(record)
    assert paused.status == WorkflowStatus.PAUSED_PUBLICATION_APPROVAL
    assert paused.plan is not None
    assert paused.research_output is not None and len(paused.research_output.claims) >= 1
    assert paused.critic_evaluation is not None and paused.critic_evaluation.decision.value == "PASS"
    assert paused.report is not None
    assert paused.saved_report_id is None  # Never saved automatically!
    assert paused.current_approval_id is not None

    # Simulate application restart by creating a brand new orchestrator reading same SQLite DB
    restarted_orch = _make_orchestrator(test_env, mode="normal")
    test_env["approval_service"].submit_decision(
        paused.current_approval_id,
        ApprovalDecision.APPROVE,
        "Verified citations and summary.",
    )
    completed = await restarted_orch.resume_workflow(paused.workflow_id)
    assert completed.status == WorkflowStatus.COMPLETED
    assert completed.saved_report_id is not None
    saved = test_env["repository"].get_report(completed.saved_report_id)
    assert saved is not None
    assert saved.approval_id == paused.current_approval_id


@pytest.mark.asyncio
async def test_2_contradictory_evidence_approve_request_changes_and_reject(test_env):
    """TEST 2: Contradictory evidence pauses for HUMAN_REVIEW; test Request Changes, Approve, and Reject."""
    orch = _make_orchestrator(test_env, mode="contradiction")
    record = WorkflowRecord(
        workflow_id="wf_test2_conflict",
        research_question="Compare empirical Study A and Study B on optimal RAG chunk size.",
        execution_mode="real",
    )
    paused = await orch.run_new_workflow(record)
    assert paused.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert paused.critic_evaluation is not None
    assert len(paused.critic_evaluation.contradictions) >= 1
    assert paused.report is None  # Blocked before report generation!

    # Path A: Request Changes -> loops back to Research -> Critic -> pauses again
    test_env["approval_service"].submit_decision(
        paused.current_approval_id,
        ApprovalDecision.REQUEST_CHANGES,
        "Double-check chunk size caveats in both studies.",
    )
    paused_again = await orch.resume_workflow(paused.workflow_id)
    assert paused_again.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert paused_again.current_approval_id != paused.current_approval_id

    # Path B: Approve -> proceeds to Report -> Publication Approval -> Approve -> Saved
    test_env["approval_service"].submit_decision(
        paused_again.current_approval_id,
        ApprovalDecision.APPROVE,
        "Both conflicting viewpoints should be documented in final brief.",
    )
    pub_paused = await orch.resume_workflow(paused.workflow_id)
    assert pub_paused.status == WorkflowStatus.PAUSED_PUBLICATION_APPROVAL
    assert pub_paused.report is not None

    test_env["approval_service"].submit_decision(
        pub_paused.current_approval_id,
        ApprovalDecision.APPROVE,
        "Publish.",
    )
    completed = await orch.resume_workflow(paused.workflow_id)
    assert completed.status == WorkflowStatus.COMPLETED
    assert completed.saved_report_id is not None

    # Path C: Rejection behavior on a separate workflow
    record_rej = WorkflowRecord(
        workflow_id="wf_test2_reject",
        research_question="Compare Study A and Study B chunking findings.",
        execution_mode="real",
    )
    paused_rej = await orch.run_new_workflow(record_rej)
    test_env["approval_service"].submit_decision(
        paused_rej.current_approval_id,
        ApprovalDecision.REJECT,
        "Insufficient clarity.",
    )
    rejected = await orch.resume_workflow(record_rej.workflow_id)
    assert rejected.status == WorkflowStatus.REJECTED
    assert rejected.saved_report_id is None


@pytest.mark.asyncio
async def test_3_unsupported_question_safe_refusal(test_env):
    """TEST 3: Unsupported out-of-KB question triggers INSUFFICIENT_EVIDENCE with zero fabricated report."""
    orch = _make_orchestrator(test_env, mode="normal")
    record = WorkflowRecord(
        workflow_id="wf_test3_unsupported",
        research_question="What is the exact chemical formula for alien Mars rocket propellant in 2045?",
        execution_mode="real",
    )
    res = await orch.run_new_workflow(record)
    assert res.status == WorkflowStatus.INSUFFICIENT_EVIDENCE
    assert res.refusal_message is not None
    assert res.report is None
    assert res.saved_report_id is None


@pytest.mark.asyncio
async def test_4_mcp_failure_retry_and_graceful_pause(test_env):
    """TEST 4: Simulated MCP timeout retries and pauses safely without crashing."""
    orch = _make_orchestrator(test_env, mode="normal")
    record = WorkflowRecord(
        workflow_id="wf_test4_mcp_fail",
        research_question="Explain ReAct reasoning and acting.",
        execution_mode="real",
        failure_simulation=FailureSimulationConfig(
            enabled=True,
            simulate_mcp_timeout=True,
        ),
    )
    res = await orch.run_new_workflow(record)
    assert res.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert res.error_message is not None
    assert len(res.mcp_trace) >= 1
    assert res.mcp_trace[0].status == "FAILED"
    assert res.mcp_trace[0].attempts == test_env["settings"].mcp_max_retries


@pytest.mark.asyncio
async def test_5_malformed_structured_output_rejected_and_retried(test_env):
    """TEST 5: Simulated malformed agent JSON output is rejected by Pydantic after retries."""
    orch = _make_orchestrator(test_env, mode="normal")
    record = WorkflowRecord(
        workflow_id="wf_test5_malformed",
        research_question="Explain Transformer self-attention.",
        execution_mode="real",
        failure_simulation=FailureSimulationConfig(
            enabled=True,
            simulate_malformed_agent_output=True,
        ),
    )
    res = await orch.run_new_workflow(record)
    assert res.status == WorkflowStatus.FAILED
    assert res.error_message is not None
    assert "Failed to produce valid" in res.error_message
    assert res.report is None


@pytest.mark.asyncio
async def test_max_revision_cycles_enforced(test_env):
    """Verify Critic -> Revise loop obeys max_revision_cycles and escalates to HUMAN_REVIEW."""
    orch = _make_orchestrator(test_env, mode="low_confidence")
    record = WorkflowRecord(
        workflow_id="wf_max_rev",
        research_question="Explain RAG grounding mechanisms.",
        execution_mode="real",
        confidence_threshold=0.80,
        max_revision_cycles=2,
    )
    res = await orch.run_new_workflow(record)
    assert res.revision_count == 2
    assert res.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert res.report is None


def test_fastapi_endpoints_and_report_downloads(test_env):
    """Verify FastAPI UI, health, workflow, approval, and Markdown/PDF download endpoints."""
    app = create_app(test_env["settings"])
    with TestClient(app) as client:
        # Inject our test StubOllamaService + live MCP client
        services: AppServices = app.state.services
        services.ollama_service = StubOllamaService(mode="normal")
        services.orchestrator.ollama = services.ollama_service
        services.orchestrator.planner.ollama = services.ollama_service
        services.orchestrator.researcher.ollama = services.ollama_service
        services.orchestrator.critic.ollama = services.ollama_service
        services.orchestrator.reporter.ollama = services.ollama_service

        ui_resp = client.get("/")
        assert ui_resp.status_code == 200
        assert "DOTMappers" in ui_resp.text

        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["mcp"]["available"] is True

        # Start workflow via API
        create_resp = client.post(
            "/api/workflows",
            json={
                "research_question": "How does Retrieval-Augmented Generation work?",
                "confidence_threshold": 0.70,
                "max_revision_cycles": 2,
            },
        )
        assert create_resp.status_code == 200
        wf_id = create_resp.json()["workflow_id"]

        # Poll briefly until background task reaches PAUSED_PUBLICATION_APPROVAL
        import time

        wf_data = None
        for _ in range(50):
            wf_data = client.get(f"/api/workflows/{wf_id}").json()["workflow"]
            if wf_data["status"] == "PAUSED_PUBLICATION_APPROVAL":
                break
            time.sleep(0.1)

        assert wf_data is not None
        assert wf_data["status"] == "PAUSED_PUBLICATION_APPROVAL"
        apr_id = wf_data["current_approval_id"]

        # Approve publication and verify report download in MD & PDF
        decide_resp = client.post(
            f"/api/approvals/{apr_id}/decide",
            json={"decision": "APPROVE", "reviewer_comments": "Approved via API", "auto_resume": True},
        )
        assert decide_resp.status_code == 200
        completed_wf = decide_resp.json()["workflow"]
        assert completed_wf["status"] == "COMPLETED"
        rep_id = completed_wf["saved_report_id"]

        md_resp = client.get(f"/api/reports/{rep_id}/download?format=md")
        assert md_resp.status_code == 200
        assert "Executive Summary" in md_resp.text

        pdf_resp = client.get(f"/api/reports/{rep_id}/download?format=pdf")
        assert pdf_resp.status_code == 200
        assert pdf_resp.content.startswith(b"%PDF")
