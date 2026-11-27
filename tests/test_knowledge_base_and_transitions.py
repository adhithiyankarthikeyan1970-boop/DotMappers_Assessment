"""Tests for knowledge base ingestion, empty KB handling, state transitions, and persistence."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.database.models import WorkflowRecord, WorkflowStatus
from app.graph.transitions import InvalidTransitionError, validate_transition
from app.services.knowledge_base import KnowledgeBaseService
from tests.conftest import DeterministicEmbeddingService


def test_knowledge_base_stats_and_empty_handling(tmp_path: Path, test_env):
    kb = test_env["knowledge_base"]
    stats = kb.get_stats()
    assert stats["document_count"] == 6
    assert stats["total_pages"] >= 6
    assert stats["total_chunks"] >= 5

    empty_kb = KnowledgeBaseService(
        documents_dir=tmp_path / "empty_docs",
        vector_store_dir=tmp_path / "empty_vec",
        embedding_service=DeterministicEmbeddingService(),
    )
    res = empty_kb.search("Attention is all you need", top_k=3)
    assert res.knowledge_base_empty is True
    assert res.total_matches == 0


def test_state_transition_guardrails():
    assert validate_transition(WorkflowStatus.PENDING, WorkflowStatus.PLANNING) == WorkflowStatus.PLANNING
    assert validate_transition(WorkflowStatus.CRITIQUE, WorkflowStatus.REVISING) == WorkflowStatus.REVISING
    with pytest.raises(InvalidTransitionError):
        validate_transition(WorkflowStatus.PLANNING, WorkflowStatus.COMPLETED)
    with pytest.raises(InvalidTransitionError):
        validate_transition(WorkflowStatus.REFUSED, WorkflowStatus.REPORTING)


def test_sqlite_workflow_persistence(test_env):
    repo = test_env["repository"]
    wf = WorkflowRecord(
        workflow_id="wf_persist_01",
        research_question="How does ReAct work?",
        status=WorkflowStatus.PAUSED_HUMAN_REVIEW,
        checkpoint_node="HUMAN_REVIEW_GATE",
    )
    repo.save_workflow(wf)
    loaded = repo.get_workflow("wf_persist_01")
    assert loaded is not None
    assert loaded.status == WorkflowStatus.PAUSED_HUMAN_REVIEW
    assert loaded.checkpoint_node == "HUMAN_REVIEW_GATE"
