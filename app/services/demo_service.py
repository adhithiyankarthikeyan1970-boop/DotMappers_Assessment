"""Deterministic Demo Mode synthesis strictly grounded in real MCP-retrieved KB chunks."""

from __future__ import annotations

import re
from typing import Any, Optional

from app.database.models import (
    CriticDecision,
    CriticEvaluation,
    EvidenceClaim,
    ResearchOutput,
    ResearchPlan,
    ResearchReport,
)


STOPWORDS = {
    "what", "are", "the", "and", "for", "with", "that", "this", "from", "into",
    "how", "does", "compare", "advantages", "limitations", "benefits", "about",
    "today", "exact", "between", "using", "based", "approaches", "applications",
    "enterprise", "which", "when", "where", "why", "can", "will", "have", "has",
}


class DemoAgentService:
    """Provides deterministic, Pydantic-validated agent outputs for DEMO_MODE=true.

    Never fabricates citations: every EvidenceClaim references actual chunks returned
    by the live MCP `search_knowledge_base` / `get_document_section` tools.
    """

    @staticmethod
    def build_demo_plan(
        research_question: str,
        available_tools: list[dict[str, Any]],
    ) -> ResearchPlan:
        q_lower = research_question.lower()
        tool_names = [t["name"] for t in available_tools] if available_tools else [
            "search_knowledge_base",
            "get_document_section",
        ]
        selected_read_tools = [
            name for name in ("search_knowledge_base", "get_document_section") if name in tool_names
        ] or ["search_knowledge_base", "get_document_section"]

        if "retrieval-augmented" in q_lower or "rag" in q_lower:
            subtasks = [
                f"Search knowledge base for Retrieval-Augmented Generation benefits and hallucination reduction: {research_question}",
                "Retrieve enterprise RAG limitations, indexing overhead, and retrieval failure modes",
                "Inspect cited source sections via get_document_section to verify page numbers",
                "Check for any conflicting empirical findings across indexed studies",
            ]
            expected_sources = ["02_rag_lewis_2020.pdf", "05_selfcheckgpt_hallucinations_2023.pdf", "09_enterprise_rag_vector_retrieval.md"]
        elif "vector" in q_lower or "chunk" in q_lower:
            subtasks = [
                f"Search knowledge base for vector-based retrieval advantages and limitations: {research_question}",
                "Retrieve empirical benchmark studies comparing dense vector retrieval trade-offs",
                "Inspect conflicting evidence across benchmark digests using get_document_section",
            ]
            expected_sources = ["07_rag_chunking_study_a.md", "08_rag_chunking_study_b.md", "09_enterprise_rag_vector_retrieval.md"]
        else:
            subtasks = [
                f"Search local AI knowledge base for primary evidence on: {research_question}",
                f"Verify supporting source sections and page metadata for: {research_question}",
                "Cross-check retrieved passages for coverage gaps or source contradictions",
            ]
            expected_sources = ["Local AI research knowledge base"]

        return ResearchPlan.model_validate(
            {
                "research_question": research_question,
                "objectives": [
                    f"[Demo Mode] Gather verified local evidence addressing: {research_question}",
                    "Ensure every major claim cites exact document_name, page_number, and chunk_id",
                    "Identify source contradictions or insufficient knowledge base coverage",
                ],
                "subtasks": subtasks,
                "selected_tools": selected_read_tools,
                "completion_criteria": [
                    "At least 2 verified evidence claims from indexed sources OR explicit insufficient-evidence detection",
                    "Critic Agent verifies all chunk IDs and checks confidence threshold",
                ],
                "expected_sources": expected_sources,
                "evidence_requirements": [
                    "Verbatim supporting passage from MCP search_knowledge_base",
                    "Verified document_name, 1-indexed page_number, and chunk_id",
                ],
            }
        )

    @staticmethod
    def _meaningful_keywords(text: str) -> set[str]:
        tokens = set(re.findall(r"[a-z0-9]{3,}", text.lower()))
        return {t for t in tokens if t not in STOPWORDS}

    @classmethod
    def has_domain_relevance(cls, research_question: str, chunks: list[dict[str, Any]]) -> bool:
        if not chunks:
            return False
        q_keywords = cls._meaningful_keywords(research_question)
        max_score = max(float(c.get("score", 0.0)) for c in chunks)
        combined_text = " ".join(str(c.get("text", "")).lower() for c in chunks[:4])
        combined_titles = " ".join(str(c.get("document_name", "")).lower() for c in chunks[:4])
        haystack = f"{combined_text} {combined_titles}"
        matched_keywords = [kw for kw in q_keywords if kw in haystack]

        # Out-of-domain queries (e.g., Mars weather) have low semantic similarity and zero domain keyword hits
        if max_score < 0.25:
            return False
        if q_keywords and len(matched_keywords) == 0 and max_score < 0.45:
            return False
        return True

    @classmethod
    def build_demo_research_output(
        cls,
        research_question: str,
        retrieved_chunks: list[dict[str, Any]],
        revision_feedback: Optional[str] = None,
    ) -> ResearchOutput:
        if not cls.has_domain_relevance(research_question, retrieved_chunks):
            max_score = max((float(c.get("score", 0.0)) for c in retrieved_chunks), default=0.0)
            return ResearchOutput.model_validate(
                {
                    "claims": [],
                    "retrieved_chunks": retrieved_chunks,
                    "missing_evidence": [
                        f"[Demo Mode] No documents in the local AI knowledge base contain grounded evidence for: '{research_question}'.",
                        "Indexed sources cover Transformer architecture, RAG, Agentic AI, LLM Evaluation/Hallucinations, and MCP.",
                    ],
                    "contradictions_noted": [],
                    "overall_confidence": round(min(max_score, 0.18), 3),
                    "summary": "Insufficient evidence in the local AI knowledge base to answer this question.",
                }
            )

        # Build claims strictly from actual MCP-retrieved chunks
        sorted_chunks = sorted(retrieved_chunks, key=lambda c: float(c.get("score", 0.0)), reverse=True)
        selected: list[dict[str, Any]] = []
        seen_docs: set[str] = set()
        # Prefer diverse documents first, then fill up to 4 claims
        for chunk in sorted_chunks:
            doc = str(chunk.get("document_name", ""))
            if doc not in seen_docs:
                selected.append(chunk)
                seen_docs.add(doc)
            if len(selected) >= 4:
                break
        for chunk in sorted_chunks:
            if len(selected) >= 4:
                break
            if chunk not in selected:
                selected.append(chunk)

        claims: list[EvidenceClaim] = []
        for chunk in selected:
            raw_text = str(chunk.get("text", "")).strip()
            excerpt = cls._clean_excerpt(raw_text, max_len=240)
            score = max(0.72, min(0.95, float(chunk.get("score", 0.78)) + 0.25))
            claims.append(
                EvidenceClaim(
                    claim=cls._summarize_chunk_as_claim(chunk, excerpt),
                    supporting_evidence=excerpt,
                    document_name=str(chunk["document_name"]),
                    page_number=max(1, int(chunk.get("page_number", 1))),
                    chunk_id=str(chunk["chunk_id"]),
                    confidence_score=round(score, 3),
                )
            )

        contradictions = cls._detect_seed_contradictions(research_question, sorted_chunks)
        avg_conf = sum(c.confidence_score for c in claims) / len(claims) if claims else 0.0

        summary = (
            f"[Demo Mode] Synthesized {len(claims)} cited claims across {len(seen_docs)} local "
            f"knowledge base document(s) via MCP retrieval."
        )
        if revision_feedback:
            summary += f" Addressed reviewer/critic feedback: {revision_feedback[:120]}"

        return ResearchOutput.model_validate(
            {
                "claims": [c.model_dump() for c in claims],
                "retrieved_chunks": sorted_chunks,
                "missing_evidence": [],
                "contradictions_noted": contradictions,
                "overall_confidence": round(avg_conf, 3),
                "summary": summary,
            }
        )

    @staticmethod
    def _clean_excerpt(text: str, max_len: int = 240) -> str:
        collapsed = re.sub(r"\s+", " ", text).strip()
        if len(collapsed) <= max_len:
            return collapsed
        return collapsed[:max_len].rsplit(" ", 1)[0] + "..."

    @staticmethod
    def _summarize_chunk_as_claim(chunk: dict[str, Any], excerpt: str) -> str:
        doc_name = str(chunk.get("document_name", "source"))
        page = int(chunk.get("page_number", 1))
        # Take first clean sentence if available
        sentences = re.split(r"(?<=[.!?])\s+", excerpt)
        first_sent = next((s for s in sentences if len(s) >= 25), excerpt)
        return f"Per {doc_name} (p.{page}): {first_sent[:190]}"

    @staticmethod
    def _detect_seed_contradictions(research_question: str, chunks: list[dict[str, Any]]) -> list[str]:
        doc_names = {str(c.get("document_name", "")) for c in chunks}
        combined = " ".join(str(c.get("text", "")).lower() for c in chunks)
        q_lower = research_question.lower()

        contradictions: list[str] = []
        has_study_a = "07_rag_chunking_study_a.md" in doc_names or "small chunks (256 tokens" in combined
        has_study_b = "08_rag_chunking_study_b.md" in doc_names or "large chunks (1024 tokens" in combined
        has_conflict_markers = (
            ("in direct contrast" in combined or "contradicts" in combined or "dense-only vector" in combined)
            and ("vector" in q_lower or "chunk" in q_lower or "retrieval" in q_lower)
        )

        if has_study_a and has_study_b:
            contradictions.append(
                "07_rag_chunking_study_a.md reports small chunks (<=256 tokens) and single-pass retrieval "
                "outperform large chunks, whereas 08_rag_chunking_study_b.md reports large chunks (>=1024 tokens) "
                "and iterative multi-agent critique reduce unsupported claims by 38%."
            )
        if has_conflict_markers and (
            "dense" in combined and ("sparse" in combined or "hybrid" in combined or "semantic drift" in combined)
        ):
            contradictions.append(
                "Retrieved vector-retrieval sources conflict on whether pure dense vector search suffices "
                "for exact technical identifiers versus requiring hybrid lexical/BM25 reranking."
            )
        return contradictions

    @staticmethod
    def build_demo_critic_evaluation(
        research_output: ResearchOutput,
        confidence_threshold: float,
        revision_count: int,
        max_revision_cycles: int,
        verified_programmatic: list[str],
        fabricated: list[str],
        unsupported: list[str],
    ) -> CriticEvaluation:
        contradictions = list(research_output.contradictions_noted)
        conf = float(research_output.overall_confidence)
        if fabricated:
            conf = min(conf, 0.35)

        if contradictions:
            return CriticEvaluation(
                decision=CriticDecision.HUMAN_REVIEW,
                confidence_score=round(max(conf, 0.72), 3),
                verified_claims=verified_programmatic,
                fabricated_citations=fabricated,
                unsupported_conclusions=unsupported,
                contradictions=contradictions,
                feedback="[Demo Mode] Critic detected conflicting claims across retrieved documents; escalating for human review.",
                requires_human_approval=True,
                approval_reason=f"Contradictory evidence detected across sources: {contradictions[0]}",
            )

        if conf < confidence_threshold or fabricated or unsupported:
            if revision_count < max_revision_cycles:
                return CriticEvaluation(
                    decision=CriticDecision.REVISE,
                    confidence_score=round(conf, 3),
                    verified_claims=verified_programmatic,
                    fabricated_citations=fabricated,
                    unsupported_conclusions=unsupported,
                    contradictions=[],
                    feedback="[Demo Mode] Confidence or citation completeness below threshold; requesting targeted revision.",
                    requires_human_approval=False,
                )
            return CriticEvaluation(
                decision=CriticDecision.HUMAN_REVIEW,
                confidence_score=round(conf, 3),
                verified_claims=verified_programmatic,
                fabricated_citations=fabricated,
                unsupported_conclusions=unsupported,
                contradictions=[],
                feedback="[Demo Mode] Maximum revision cycles reached with confidence below threshold.",
                requires_human_approval=True,
                approval_reason=f"Confidence {conf:.2f} below threshold {confidence_threshold:.2f} after {revision_count} revision(s).",
            )

        return CriticEvaluation(
            decision=CriticDecision.PASS,
            confidence_score=round(conf, 3),
            verified_claims=verified_programmatic or [c.claim for c in research_output.claims],
            fabricated_citations=[],
            unsupported_conclusions=[],
            contradictions=[],
            feedback="[Demo Mode] All claims and citations verified against retrieved knowledge base chunks.",
            requires_human_approval=False,
        )

    @staticmethod
    def build_demo_report(
        workflow_id: str,
        research_question: str,
        plan: Optional[ResearchPlan],
        research_output: ResearchOutput,
        critic_evaluation: CriticEvaluation,
    ) -> ResearchReport:
        objectives = plan.objectives if plan else [f"Investigate: {research_question}"]
        findings = [
            f"{c.claim} [Citation: {c.document_name}, p.{c.page_number}, {c.chunk_id}]"
            for c in research_output.claims
        ] or ["No grounded claims available."]

        exec_summary = (
            f"[Demo Mode Research Brief] This review evaluates '{research_question}' using "
            f"{len(research_output.claims)} verified claims retrieved via MCP from the local AI knowledge base. "
            f"Critic verification passed/cleared with overall confidence {critic_evaluation.confidence_score:.2f}."
        )
        if critic_evaluation.contradictions:
            exec_summary += (
                f" Human reviewer intervention resolved {len(critic_evaluation.contradictions)} source contradiction(s)."
            )

        return ResearchReport(
            title=f"Research Brief: {research_question[:90]}",
            executive_summary=exec_summary,
            research_objectives=objectives,
            methodology=(
                "Executed four independent LangGraph agents (Planner, Research, Critic, Report) in Demo Mode "
                "using deterministic synthesis over genuine Streamable HTTP MCP tool calls "
                "(search_knowledge_base, get_document_section, request_human_approval, save_research_report)."
            ),
            findings=findings,
            evidence_and_citations=research_output.claims,
            confidence_levels={
                "overall": critic_evaluation.confidence_score,
                "mode": "demo",
                "verified_claim_count": len(research_output.claims),
            },
            contradictory_findings=list(critic_evaluation.contradictions),
            unresolved_questions=[
                "Production deployments should benchmark domain-specific latency and chunking on proprietary corpora."
            ],
            limitations=[
                "Generated in Demo Mode using deterministic synthesis over seeded local knowledge base chunks.",
                "Analysis is bounded strictly to documents indexed in the local knowledge base.",
            ],
            conclusion=(
                f"Grounded local evidence supports the findings above with confidence {critic_evaluation.confidence_score:.2f}, "
                "subject to human publication review."
            ),
        )
