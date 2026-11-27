"""Pytest fixtures including a live Streamable HTTP MCP Server and isolated temp storage."""

from __future__ import annotations

import json
import socket
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import pytest
import uvicorn

from app.config import Settings
from app.database.db import Database
from app.database.models import (
    CriticDecision,
    CriticEvaluation,
    EvidenceClaim,
    ResearchOutput,
    ResearchPlan,
    ResearchReport,
)
from app.database.repository import ResearchRepository
from app.graph.workflow import WorkflowOrchestrator
from app.mcp.client import ResearchMCPClient
from app.mcp.server import MCPServiceContainer, create_mcp_server
from app.services.approval_service import ApprovalService
from app.services.embeddings import LocalEmbeddingService
from app.services.knowledge_base import KnowledgeBaseService
from app.services.ollama_service import OllamaService


class DeterministicEmbeddingService(LocalEmbeddingService):
    """Fast deterministic local embedding provider for isolated unit tests."""

    def __init__(self) -> None:
        super().__init__(model_name="deterministic-test-embedder")

    def _initialize(self) -> None:
        self._backend_name = "deterministic-test-embedder"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._hash_embed(t) for t in texts]


class StubOllamaService(OllamaService):
    """Deterministic OllamaService stub for testing orchestration and Pydantic validation."""

    def __init__(self, mode: str = "normal") -> None:
        super().__init__(base_url="http://127.0.0.1:11434", model="llama3.2:latest")
        self.mode = mode
        self.calls: list[str] = []

    async def check_health(self) -> dict[str, Any]:
        return {
            "available": True,
            "base_url": self.base_url,
            "configured_model": self.configured_model,
            "active_model": "llama3.2:latest",
            "installed_models": ["llama3.2:latest"],
            "error": None,
        }

    async def generate_raw_json(
        self,
        system_prompt: str,
        user_prompt: str,
        simulate_failure: bool = False,
        simulate_malformed: bool = False,
    ) -> str:
        if simulate_failure or simulate_malformed:
            return await super().generate_raw_json(
                system_prompt,
                user_prompt,
                simulate_failure=simulate_failure,
                simulate_malformed=simulate_malformed,
            )

        self.calls.append(system_prompt[:60])

        # Identify which agent is calling based on its distinct system role header
        if "independent Planner Agent" in system_prompt:
            return ResearchPlan(
                research_question=self._extract_question(user_prompt),
                objectives=["Retrieve grounded evidence from local knowledge base"],
                subtasks=["Search local papers for core mechanisms and benchmarks"],
                selected_tools=["search_knowledge_base", "get_document_section"],
                completion_criteria=["Verify every claim with document name, page, and chunk_id"],
                expected_sources=["Local AI research papers"],
                evidence_requirements=["Exact chunk_id and page_number"],
            ).model_dump_json()

        if "independent Research Agent" in system_prompt:
            chunks = self._extract_chunks_from_prompt(user_prompt)
            if self.mode == "fabricated_citation" and chunks:
                c0 = chunks[0]
                return ResearchOutput(
                    claims=[
                        EvidenceClaim(
                            claim="Fabricated claim pointing to nonexistent chunk.",
                            supporting_evidence="Unrelated fabricated evidence text.",
                            document_name=c0["document_name"],
                            page_number=999,
                            chunk_id="nonexistent_chunk_999",
                            confidence_score=0.90,
                        )
                    ],
                    missing_evidence=[],
                    contradictions_noted=[],
                    overall_confidence=0.40,
                    summary="Fabricated test output.",
                ).model_dump_json()

            if self.mode == "low_confidence" and chunks:
                c0 = chunks[0]
                return ResearchOutput(
                    claims=[
                        EvidenceClaim(
                            claim="Tentative finding with weak confidence.",
                            supporting_evidence=c0["text"][:140],
                            document_name=c0["document_name"],
                            page_number=c0["page_number"],
                            chunk_id=c0["chunk_id"],
                            confidence_score=0.45,
                        )
                    ],
                    missing_evidence=["Additional corroborating studies needed"],
                    contradictions_noted=[],
                    overall_confidence=0.45,
                    summary="Low confidence research output.",
                ).model_dump_json()

            claims = []
            for chunk in chunks[:2]:
                claims.append(
                    EvidenceClaim(
                        claim=f"Evidence from {chunk['document_name']} supports findings on this topic.",
                        supporting_evidence=chunk["text"][:180],
                        document_name=chunk["document_name"],
                        page_number=chunk["page_number"],
                        chunk_id=chunk["chunk_id"],
                        confidence_score=0.88,
                    )
                )
            contradictions = []
            if self.mode == "contradiction":
                contradictions = [
                    "Study A reports small chunks (<=256 tokens) outperform large chunks, whereas Study B reports large chunks (>=1024 tokens) outperform small chunks."
                ]
            return ResearchOutput(
                claims=claims,
                missing_evidence=[],
                contradictions_noted=contradictions,
                overall_confidence=0.86 if claims else 0.1,
                summary="Synthesized grounded evidence from MCP retrieval.",
            ).model_dump_json()

        if "independent Critic Agent" in system_prompt:
            if self.mode == "contradiction":
                return CriticEvaluation(
                    decision=CriticDecision.HUMAN_REVIEW,
                    confidence_score=0.78,
                    verified_claims=["Both Study A and Study B citations verified."],
                    fabricated_citations=[],
                    unsupported_conclusions=[],
                    contradictions=[
                        "Study A recommends small chunks (<=256 tokens) while Study B recommends large chunks (>=1024 tokens)."
                    ],
                    feedback="Contradictory findings detected across Study A and Study B.",
                    requires_human_approval=True,
                    approval_reason="Contradictory evidence detected across sources.",
                ).model_dump_json()

            if self.mode == "low_confidence":
                return CriticEvaluation(
                    decision=CriticDecision.REVISE,
                    confidence_score=0.45,
                    verified_claims=["Tentative finding with weak confidence."],
                    fabricated_citations=[],
                    unsupported_conclusions=["Confidence below threshold; revise retrieval."],
                    contradictions=[],
                    feedback="Retrieve stronger supporting passages.",
                    requires_human_approval=False,
                ).model_dump_json()

            return CriticEvaluation(
                decision=CriticDecision.PASS,
                confidence_score=0.89,
                verified_claims=["All claims verified against retrieved chunks."],
                fabricated_citations=[],
                unsupported_conclusions=[],
                contradictions=[],
                feedback="Evidence quality and citation grounding pass verification.",
                requires_human_approval=False,
            ).model_dump_json()

        if "independent Report Agent" in system_prompt:
            return ResearchReport(
                title="AI Research Review Brief",
                executive_summary="Grounded synthesis of local AI literature verified by Critic Agent.",
                methodology="Multi-agent LangGraph pipeline using MCP Streamable HTTP retrieval.",
                findings=[
                    "RAG grounds generation in retrieved passages to mitigate parametric hallucinations.",
                    "ReAct interleaves reasoning traces with verifiable tool actions.",
                ],
                evidence_and_citations=[],
                confidence_levels={"overall": 0.89},
                contradictory_findings=[],
                unresolved_questions=["Long-horizon multi-hop calibration remains open."],
                limitations=["Bounded to documents indexed in the local knowledge base."],
            ).model_dump_json()

        raise RuntimeError("Unexpected prompt in StubOllamaService")

    @staticmethod
    def _extract_question(prompt: str) -> str:
        for line in prompt.splitlines():
            if line.startswith("Research Question:"):
                return line.split(":", 1)[1].strip()
        return "AI Research Question"

    @staticmethod
    def _extract_chunks_from_prompt(prompt: str) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        for line in prompt.splitlines():
            line = line.strip()
            if line.startswith("{") and "chunk_id" in line:
                try:
                    chunks.append(json.loads(line))
                except Exception:
                    pass
        return chunks


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _seed_test_documents(docs_dir: Path) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    docs = {
        "01_rag_overview.md": (
            "<!-- PAGE 1 -->\n# Retrieval-Augmented Generation\n"
            "Retrieval-Augmented Generation (RAG) combines parametric seq2seq models with non-parametric dense retrieval "
            "over Wikipedia passages to reduce factual hallucinations and improve knowledge-intensive NLP accuracy.\n"
            "<!-- PAGE 2 -->\n# RAG Grounding\n"
            "RAG allows knowledge updates without retraining model parameters by refreshing the local vector index."
        ),
        "02_react_agents.md": (
            "<!-- PAGE 1 -->\n# ReAct Reasoning and Acting\n"
            "ReAct interleaves chain-of-thought reasoning traces with external tool actions, reducing hallucination and "
            "error propagation compared to reasoning-only prompting."
        ),
        "03_transformer_arch.md": (
            "<!-- PAGE 1 -->\n# Attention Is All You Need\n"
            "The Transformer architecture relies entirely on scaled dot-product self-attention mechanisms, replacing recurrence "
            "and convolutions for parallelizable sequence transduction."
        ),
        "04_study_a_conflict.md": (
            "<!-- PAGE 1 -->\n# Empirical Study A\n"
            "Study A concludes that small chunks (256 tokens or smaller) outperform large chunks (1024+ tokens) by 14.2% "
            "and recommends temperature 0.0 without iterative critique."
        ),
        "05_study_b_conflict.md": (
            "<!-- PAGE 1 -->\n# Empirical Study B\n"
            "In direct contradiction to Study A, Study B concludes that large chunks (1024 tokens or larger) outperform "
            "small chunks (256 tokens) by 11.8% and finds multi-agent critique at temperature 0.1 cuts unsupported claims by 38%."
        ),
        "06_enterprise_rag_vector.md": (
            "<!-- PAGE 1 -->\n# Enterprise RAG and Vector Retrieval\n"
            "Benefits of Retrieval-Augmented Generation in enterprise AI applications include reduced hallucinations, "
            "traceable source citations, and dynamic knowledge updates without retraining. Limitations include retrieval "
            "latency, indexing overhead, and chunk boundary fragmentation.\n"
            "<!-- PAGE 2 -->\n# Vector-Based Retrieval Approaches\n"
            "Vector-based retrieval approaches provide semantic matching and scalable ANN search, but face exact-term "
            "limitations. In direct contrast, Study A recommends small chunks while Study B recommends large chunks "
            "or hybrid sparse-dense reranking."
        ),
    }
    manifest = {}
    for name, content in docs.items():
        (docs_dir / name).write_text(content, encoding="utf-8")
        manifest[name] = {"title": name, "subject": "ai-research", "source_url": "local-test"}
    (docs_dir / "sources_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


@pytest.fixture()
def test_env(tmp_path: Path):
    """Create isolated settings, seeded KB, SQLite DB, and live Streamable HTTP MCP server."""
    port = _free_port()
    docs_dir = tmp_path / "documents"
    vector_dir = tmp_path / "vector_store"
    reports_dir = tmp_path / "reports"
    db_path = tmp_path / "research_test.db"

    _seed_test_documents(docs_dir)

    settings = Settings(
        app_env="test",
        mcp_host="127.0.0.1",
        mcp_port=port,
        mcp_server_url=f"http://127.0.0.1:{port}/mcp",
        mcp_timeout_seconds=5.0,
        mcp_max_retries=2,
        mcp_retry_base_delay=0.05,
        sqlite_db_path=str(db_path),
        documents_dir=str(docs_dir),
        vector_store_dir=str(vector_dir),
        reports_dir=str(reports_dir),
        confidence_threshold=0.70,
        max_revision_cycles=2,
    )

    container = MCPServiceContainer.__new__(MCPServiceContainer)
    container.settings = settings
    container.db = Database(db_path)
    container.repository = ResearchRepository(container.db)
    container.embedding_service = DeterministicEmbeddingService()
    container.knowledge_base = KnowledgeBaseService(
        documents_dir=docs_dir,
        vector_store_dir=vector_dir,
        embedding_service=container.embedding_service,
        chunk_size=500,
        chunk_overlap=100,
    )
    container.knowledge_base.ingest_directory()
    container.approval_service = ApprovalService(container.repository)
    from app.services.report_service import ReportService

    container.report_service = ReportService(
        repository=container.repository,
        approval_service=container.approval_service,
        reports_dir=reports_dir,
    )

    mcp_server = create_mcp_server(settings=settings, container=container)
    starlette_app = mcp_server.streamable_http_app()
    config = uvicorn.Config(starlette_app, host="127.0.0.1", port=port, log_level="error")
    server = uvicorn.Server(config)

    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    health_url = f"http://127.0.0.1:{port}/health"
    for _ in range(60):
        try:
            if httpx.get(health_url, timeout=1.0).status_code == 200:
                break
        except Exception:
            pass
        time.sleep(0.1)

    mcp_client = ResearchMCPClient(
        server_url=settings.effective_mcp_url,
        timeout_seconds=settings.mcp_timeout_seconds,
        max_retries=settings.mcp_max_retries,
        retry_base_delay=settings.mcp_retry_base_delay,
    )

    try:
        yield {
            "settings": settings,
            "container": container,
            "repository": container.repository,
            "approval_service": container.approval_service,
            "knowledge_base": container.knowledge_base,
            "report_service": container.report_service,
            "mcp_client": mcp_client,
        }
    finally:
        server.should_exit = True
        thread.join(timeout=3.0)
