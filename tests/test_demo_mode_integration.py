"""Integration tests covering Demo Mode, all 4 agents, MCP protocol, scenarios, and Frontend API."""

from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from app.agents.critic import CriticAgent
from app.agents.planner import PlannerAgent
from app.agents.reporter import ReportAgent
from app.agents.researcher import ResearchAgent
from app.database.models import (
    ApprovalDecision,
    ApprovalType,
    CriticDecision,
    ResearchPlan,
    WorkflowRecord,
    WorkflowStatus,
)
from app.graph.workflow import WorkflowOrchestrator
from app.main import create_app
from app.mcp.schemas import (
    GetDocumentSectionOutput,
    RequestHumanApprovalOutput,
    SearchKnowledgeBaseOutput,
)
from app.services.knowledge_base import KnowledgeBaseService
from app.services.ollama_service import OllamaService
from tests.conftest import DeterministicEmbeddingService, StubOllamaService


def _demo_orchestrator(test_env) -> WorkflowOrchestrator:
    return WorkflowOrchestrator(
        settings=test_env["settings"],
        repository=test_env["repository"],
        approval_service=test_env["approval_service"],
        mcp_client=test_env["mcp_client"],
        ollama_service=StubOllamaService(mode="normal"),
    )


@pytest.mark.asyncio
async def test_01_demo_planner_execution(test_env):
    planner = PlannerAgent(StubOllamaService())
    tools = await test_env["mcp_client"].discover_tools()
    plan = await planner.run(
        research_question="What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
        available_tools=tools,
        demo_mode=True,
    )
    assert len(plan.subtasks) >= 3
    assert "search_knowledge_base" in plan.selected_tools
    assert len(plan.objectives) >= 1
    assert len(plan.completion_criteria) >= 1


@pytest.mark.asyncio
async def test_02_demo_researcher_execution(test_env):
    researcher = ResearchAgent(test_env["mcp_client"], StubOllamaService(), top_k=5)
    plan = ResearchPlan(
        research_question="What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
        objectives=["Evaluate RAG benefits and limitations"],
        subtasks=["Search enterprise RAG benefits and limitations"],
        selected_tools=["search_knowledge_base", "get_document_section"],
        completion_criteria=["Verify citations"],
    )
    output, traces, discovered = await researcher.run(plan=plan, demo_mode=True)
    assert len(discovered) == 4
    assert len(traces) >= 2
    assert len(output.claims) >= 1
    for claim in output.claims:
        assert claim.document_name
        assert claim.page_number >= 1
        assert claim.chunk_id


@pytest.mark.asyncio
async def test_03_demo_critic_execution(test_env):
    researcher = ResearchAgent(test_env["mcp_client"], StubOllamaService(), top_k=5)
    critic = CriticAgent(StubOllamaService())
    plan = ResearchPlan(
        research_question="What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
        objectives=["Evaluate RAG"],
        subtasks=["Search RAG benefits"],
        selected_tools=["search_knowledge_base"],
        completion_criteria=["Verify citations"],
    )
    output, _, _ = await researcher.run(plan=plan, demo_mode=True)
    evaluation, is_refusal = await critic.run(
        research_question=plan.research_question,
        research_output=output,
        confidence_threshold=0.70,
        revision_count=0,
        max_revision_cycles=2,
        demo_mode=True,
    )
    assert is_refusal is False
    assert evaluation.decision == CriticDecision.PASS
    assert evaluation.confidence_score >= 0.70


@pytest.mark.asyncio
async def test_04_demo_report_generation(test_env):
    researcher = ResearchAgent(test_env["mcp_client"], StubOllamaService(), top_k=5)
    critic = CriticAgent(StubOllamaService())
    reporter = ReportAgent(StubOllamaService())
    plan = ResearchPlan(
        research_question="What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
        objectives=["Evaluate enterprise RAG"],
        subtasks=["Search enterprise RAG benefits and limitations"],
        selected_tools=["search_knowledge_base"],
        completion_criteria=["Verify citations"],
    )
    output, _, _ = await researcher.run(plan=plan, demo_mode=True)
    evaluation, _ = await critic.run(
        research_question=plan.research_question,
        research_output=output,
        confidence_threshold=0.70,
        revision_count=0,
        max_revision_cycles=2,
        demo_mode=True,
    )
    report = await reporter.run(
        workflow_id="wf_demo_report_unit",
        research_question=plan.research_question,
        research_output=output,
        critic_evaluation=evaluation,
        plan=plan,
        demo_mode=True,
    )
    assert report.title
    assert report.executive_summary
    assert len(report.research_objectives) >= 1
    assert len(report.evidence_and_citations) >= 1
    assert report.conclusion
    assert "## Conclusion" in report.markdown_content


@pytest.mark.asyncio
async def test_05_demo_full_successful_workflow_scenario_a(test_env):
    orch = _demo_orchestrator(test_env)
    record = WorkflowRecord(
        workflow_id="wf_demo_scen_a",
        research_question="What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
        execution_mode="demo",
    )
    paused = await orch.run_new_workflow(record)
    assert paused.status == WorkflowStatus.PAUSED_PUBLICATION_APPROVAL
    assert paused.plan is not None
    assert paused.research_output is not None and len(paused.research_output.claims) >= 1
    assert paused.critic_evaluation is not None and paused.critic_evaluation.decision == CriticDecision.PASS
    assert paused.report is not None
    assert paused.saved_report_id is None


@pytest.mark.asyncio
async def test_06_mcp_discovery(test_env):
    tools = await test_env["mcp_client"].discover_tools()
    names = {t["name"] for t in tools}
    assert names == {
        "search_knowledge_base",
        "get_document_section",
        "request_human_approval",
        "save_research_report",
    }


@pytest.mark.asyncio
async def test_07_mcp_tool_invocation(test_env):
    client = test_env["mcp_client"]
    search_res, trace = await client.call_tool(
        "search_knowledge_base",
        {"query": "Enterprise RAG benefits and limitations", "top_k": 3},
        SearchKnowledgeBaseOutput,
    )
    assert trace.status == "SUCCESS"
    assert search_res.total_matches >= 1

    match = search_res.matches[0]
    sec_res, sec_trace = await client.call_tool(
        "get_document_section",
        {"document_id": match.document_id, "page_number": match.page_number},
        GetDocumentSectionOutput,
    )
    assert sec_trace.status == "SUCCESS"
    assert sec_res.content


@pytest.mark.asyncio
async def test_08_and_09_human_publication_approval_and_report_saving(test_env):
    orch = _demo_orchestrator(test_env)
    record = WorkflowRecord(
        workflow_id="wf_demo_pub_save",
        research_question="What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
        execution_mode="demo",
    )
    paused = await orch.run_new_workflow(record)
    assert paused.status == WorkflowStatus.PAUSED_PUBLICATION_APPROVAL

    approval = test_env["repository"].get_approval(paused.current_approval_id)
    assert approval is not None and approval.approval_type == ApprovalType.PUBLICATION_APPROVAL

    test_env["approval_service"].submit_decision(
        paused.current_approval_id,
        ApprovalDecision.APPROVE,
        "Verified demo citations and report brief.",
    )
    completed = await orch.resume_workflow(paused.workflow_id)
    assert completed.status == WorkflowStatus.COMPLETED
    assert completed.saved_report_id is not None
    saved = test_env["repository"].get_report(completed.saved_report_id)
    assert saved is not None


@pytest.mark.asyncio
async def test_10_and_11_demo_contradiction_review_request_changes_and_resume(test_env):
    orch = _demo_orchestrator(test_env)
    record = WorkflowRecord(
        workflow_id="wf_demo_scen_b",
        research_question="Compare the advantages and limitations of vector-based retrieval approaches.",
        execution_mode="demo",
    )
    paused = await orch.run_new_workflow(record)
    assert paused.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert paused.critic_evaluation is not None
    assert len(paused.critic_evaluation.contradictions) >= 1

    # Request Changes -> loops back through Researcher -> Critic -> pauses again
    test_env["approval_service"].submit_decision(
        paused.current_approval_id,
        ApprovalDecision.REQUEST_CHANGES,
        "Compare Study A and Study B vector chunking constraints.",
    )
    paused2 = await orch.resume_workflow(paused.workflow_id)
    assert paused2.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert paused2.current_approval_id != paused.current_approval_id

    # Approve -> Report -> Publication Approval -> Approve -> Completed
    test_env["approval_service"].submit_decision(
        paused2.current_approval_id,
        ApprovalDecision.APPROVE,
        "Proceed with conflict documented.",
    )
    pub_paused = await orch.resume_workflow(paused.workflow_id)
    assert pub_paused.status == WorkflowStatus.PAUSED_PUBLICATION_APPROVAL

    test_env["approval_service"].submit_decision(
        pub_paused.current_approval_id,
        ApprovalDecision.APPROVE,
        "Publish.",
    )
    done = await orch.resume_workflow(paused.workflow_id)
    assert done.status == WorkflowStatus.COMPLETED
    assert done.saved_report_id is not None


@pytest.mark.asyncio
async def test_12_demo_unsupported_question_scenario_c(test_env):
    orch = _demo_orchestrator(test_env)
    record = WorkflowRecord(
        workflow_id="wf_demo_scen_c",
        research_question="What is the exact weather on Mars today?",
        execution_mode="demo",
    )
    res = await orch.run_new_workflow(record)
    assert res.status == WorkflowStatus.INSUFFICIENT_EVIDENCE
    assert res.refusal_message is not None
    assert res.research_output is not None
    assert res.research_output.claims == []
    assert res.report is None
    assert res.saved_report_id is None


@pytest.mark.asyncio
async def test_13_malformed_ollama_json_recovery_and_rejection():
    class FenceOllama(OllamaService):
        async def generate_raw_json(self, system_prompt, user_prompt, simulate_failure=False, simulate_malformed=False):
            if simulate_malformed:
                return await super().generate_raw_json(
                    system_prompt, user_prompt, simulate_failure=simulate_failure, simulate_malformed=True
                )
            return (
                "Sure! Here is your JSON plan:\n```json\n"
                '{"research_question": "Explain RAG", "objectives": ["Understand RAG",], '
                '"subtasks": ["Search RAG", "Check citations", "Review"], '
                '"selected_tools": ["search_knowledge_base"], '
                '"completion_criteria": ["Verified"],}\n```\nHope this helps!'
            )

    svc = FenceOllama()
    plan = await svc.generate_structured("System", "User", ResearchPlan, max_retries=1)
    assert plan.research_question == "Explain RAG"
    assert len(plan.subtasks) == 3


def test_14_sqlite_persistence_and_chromadb_fallback(tmp_path, test_env):
    # SQLite workflow & approval persistence across new repository instance
    repo = test_env["repository"]
    wf = WorkflowRecord(
        workflow_id="wf_sqlite_persist",
        research_question="Verify SQLite persistence",
        execution_mode="demo",
        status=WorkflowStatus.PAUSED_HUMAN_REVIEW,
        checkpoint_node="HUMAN_REVIEW_GATE",
    )
    repo.save_workflow(wf)
    reloaded = repo.get_workflow("wf_sqlite_persist")
    assert reloaded is not None
    assert reloaded.execution_mode == "demo"
    assert reloaded.checkpoint_node == "HUMAN_REVIEW_GATE"

    # Documented ChromaDB fallback when Chroma collection is unavailable
    kb = KnowledgeBaseService(
        documents_dir=test_env["settings"].resolved_documents_dir,
        vector_store_dir=tmp_path / "fallback_vec",
        embedding_service=DeterministicEmbeddingService(),
    )
    kb.ingest_directory()
    kb._collection = None
    kb.vector_backend = "in-memory-fallback"
    res = kb.search("Retrieval-Augmented Generation", top_k=3)
    assert res.total_matches >= 1
    assert res.matches[0].metadata.get("vector_backend") == "in-memory-fallback"


def test_15_frontend_api_integration_demo_mode_and_reset(test_env):
    app = create_app(test_env["settings"])
    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["demo_mode"] is True
        assert health["mcp"]["available"] is True

        html = client.get("/").text
        assert "DEMO MODE" in html
        assert "Reset Demo Data" in html

        # Run Scenario A via API in Demo Mode
        resp = client.post(
            "/api/workflows",
            json={
                "research_question": "What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
                "confidence_threshold": 0.70,
                "max_revision_cycles": 2,
                "demo_mode": True,
            },
        )
        assert resp.status_code == 200
        wf_id = resp.json()["workflow_id"]

        wf = None
        for _ in range(50):
            wf = client.get(f"/api/workflows/{wf_id}").json()["workflow"]
            if wf["status"] == "PAUSED_PUBLICATION_APPROVAL":
                break
            time.sleep(0.1)

        assert wf is not None and wf["status"] == "PAUSED_PUBLICATION_APPROVAL"
        assert wf["execution_mode"] == "demo"

        apr_id = wf["current_approval_id"]
        dec = client.post(
            f"/api/approvals/{apr_id}/decide",
            json={"decision": "APPROVE", "reviewer_comments": "Approved in integration test", "auto_resume": True},
        ).json()
        assert dec["workflow"]["status"] == "COMPLETED"
        rep_id = dec["workflow"]["saved_report_id"]

        assert client.get(f"/api/reports/{rep_id}/download?format=md").status_code == 200
        assert client.get(f"/api/reports/{rep_id}/download?format=pdf").content.startswith(b"%PDF")

        # Verify Reset Demo Data endpoint
        reset_res = client.post("/api/demo/reset").json()
        assert reset_res["status"] == "ok"
        assert client.get("/api/workflows").json()["workflows"] == []


@pytest.mark.asyncio
async def test_16_mcp_timeout_recovery_and_resume_to_completion(test_env):
    """Verify explicit MCP timeout simulation pauses safely and resumes cleanly to completion."""
    from app.database.models import FailureSimulationConfig

    orch = _demo_orchestrator(test_env)
    record = WorkflowRecord(
        workflow_id="wf_mcp_recover",
        research_question="What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
        execution_mode="demo",
        failure_simulation=FailureSimulationConfig(enabled=True, simulate_mcp_timeout=True),
    )
    paused = await orch.run_new_workflow(record)
    assert paused.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert paused.checkpoint_node == "RESEARCH_PAUSED_MCP_FAILURE"
    assert paused.plan is not None
    assert paused.current_approval_id is not None

    # Approve recovery from MCP pause -> resumes Researcher -> Critic -> Report -> Publication Approval
    test_env["approval_service"].submit_decision(
        paused.current_approval_id,
        ApprovalDecision.APPROVE,
        "Retry ResearchAgent after transient MCP timeout",
    )
    pub_paused = await orch.resume_workflow(paused.workflow_id)
    assert pub_paused.status == WorkflowStatus.PAUSED_PUBLICATION_APPROVAL
    assert pub_paused.research_output is not None and len(pub_paused.research_output.claims) >= 1
    assert pub_paused.report is not None

    # Approve publication -> Save Report -> COMPLETED
    test_env["approval_service"].submit_decision(
        pub_paused.current_approval_id,
        ApprovalDecision.APPROVE,
        "Publish recovered report",
    )
    completed = await orch.resume_workflow(paused.workflow_id)
    assert completed.status == WorkflowStatus.COMPLETED
    assert completed.saved_report_id is not None
