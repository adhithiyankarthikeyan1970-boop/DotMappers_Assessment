"""Tests verifying genuine MCP client-server Streamable HTTP communication and validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.database.models import ApprovalDecision, ApprovalType
from app.mcp.client import MCPClientError
from app.mcp.schemas import (
    GetDocumentSectionOutput,
    RequestHumanApprovalOutput,
    SaveResearchReportOutput,
    SearchKnowledgeBaseOutput,
)


@pytest.mark.asyncio
async def test_mcp_tool_discovery_over_streamable_http(test_env):
    client = test_env["mcp_client"]
    health = await client.check_health()
    assert health["available"] is True
    tools = {t["name"]: t for t in health["tools"]}
    assert {
        "search_knowledge_base",
        "get_document_section",
        "request_human_approval",
        "save_research_report",
    }.issubset(tools.keys())
    assert tools["search_knowledge_base"]["read_only"] is True
    assert tools["get_document_section"]["read_only"] is True
    assert tools["request_human_approval"]["read_only"] is False
    assert tools["save_research_report"]["read_only"] is False


@pytest.mark.asyncio
async def test_mcp_read_tools_search_and_section(test_env):
    client = test_env["mcp_client"]
    search_out, search_trace = await client.call_tool(
        tool_name="search_knowledge_base",
        arguments={"query": "Retrieval-Augmented Generation hallucinations", "top_k": 3},
        output_model=SearchKnowledgeBaseOutput,
    )
    assert search_trace.status == "SUCCESS"
    assert search_out.total_matches >= 1
    first = search_out.matches[0]
    assert first.document_name
    assert first.page_number >= 1
    assert first.chunk_id

    sec_out, sec_trace = await client.call_tool(
        tool_name="get_document_section",
        arguments={"document_id": first.document_id, "page_number": first.page_number},
        output_model=GetDocumentSectionOutput,
    )
    assert sec_trace.status == "SUCCESS"
    assert sec_out.document_id == first.document_id
    assert len(sec_out.content) > 10


@pytest.mark.asyncio
async def test_mcp_input_validation_and_path_traversal_blocked(test_env):
    client = test_env["mcp_client"]
    with pytest.raises(ValidationError):
        await client.call_tool(
            tool_name="get_document_section",
            arguments={"document_id": "../../etc/passwd"},
            output_model=GetDocumentSectionOutput,
        )

    with pytest.raises(ValidationError):
        await client.call_tool(
            tool_name="search_knowledge_base",
            arguments={"query": "a", "top_k": 100},
            output_model=SearchKnowledgeBaseOutput,
        )


@pytest.mark.asyncio
async def test_mcp_unauthorized_report_save_rejected(test_env):
    from app.database.models import WorkflowRecord

    client = test_env["mcp_client"]
    approval_service = test_env["approval_service"]
    test_env["repository"].save_workflow(
        WorkflowRecord(
            workflow_id="wf_unapproved",
            research_question="Test unauthorized report saving.",
        )
    )

    # Create a PENDING publication approval (NOT approved yet)
    pending = approval_service.create_approval_request(
        workflow_id="wf_unapproved",
        approval_type=ApprovalType.PUBLICATION_APPROVAL,
        reason="Ready for publication",
    )

    with pytest.raises(MCPClientError) as exc_info:
        await client.call_tool(
            tool_name="save_research_report",
            arguments={
                "workflow_id": "wf_unapproved",
                "title": "Unauthorized Report",
                "report_content": "This report must not be saved without approval.",
                "citations": [],
                "approval_reference": pending.approval_id,
                "confidence_score": 0.9,
            },
            output_model=SaveResearchReportOutput,
        )
    assert "Unauthorized report save rejected" in str(exc_info.value)

    # Now approve it and verify saving succeeds over MCP
    approval_service.submit_decision(pending.approval_id, ApprovalDecision.APPROVE, "LGTM")
    saved_out, trace = await client.call_tool(
        tool_name="save_research_report",
        arguments={
            "workflow_id": "wf_unapproved",
            "title": "Approved Report",
            "report_content": "# Approved Report\n\nVerified content saved via MCP.",
            "citations": [],
            "approval_reference": pending.approval_id,
            "confidence_score": 0.9,
        },
        output_model=SaveResearchReportOutput,
    )
    assert trace.status == "SUCCESS"
    assert saved_out.storage_status == "SAVED"
    assert saved_out.approval_reference == pending.approval_id


@pytest.mark.asyncio
async def test_mcp_timeout_and_malformed_retry_policy(test_env):
    client = test_env["mcp_client"]

    with pytest.raises(MCPClientError) as timeout_exc:
        await client.call_tool(
            tool_name="search_knowledge_base",
            arguments={"query": "RAG architecture", "top_k": 2},
            output_model=SearchKnowledgeBaseOutput,
            simulate_timeout=True,
        )
    assert timeout_exc.value.trace is not None
    assert timeout_exc.value.trace.attempts == client.max_retries
    assert timeout_exc.value.trace.status == "FAILED"

    with pytest.raises(MCPClientError) as malformed_exc:
        await client.call_tool(
            tool_name="search_knowledge_base",
            arguments={"query": "RAG architecture", "top_k": 2},
            output_model=SearchKnowledgeBaseOutput,
            simulate_malformed=True,
        )
    assert malformed_exc.value.trace is not None
    assert malformed_exc.value.trace.attempts == client.max_retries
