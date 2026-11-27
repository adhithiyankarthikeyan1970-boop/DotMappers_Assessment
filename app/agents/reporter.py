"""Report Agent: produces structured research briefs ONLY after Critic PASS."""

from __future__ import annotations

import json
import logging
from typing import Optional

from app.database.models import (
    CriticEvaluation,
    FailureSimulationConfig,
    ResearchOutput,
    ResearchPlan,
    ResearchReport,
)
from app.services.demo_service import DemoAgentService
from app.services.ollama_service import OllamaService
from app.services.report_service import ReportService

logger = logging.getLogger(__name__)

REPORTER_SYSTEM_PROMPT = """You are the independent Report Agent in a multi-agent AI research review system.
You ONLY run after the Critic Agent has passed the evidence.
Generate a thorough, structured ResearchReport JSON containing:
- title
- executive_summary
- research_objectives
- methodology
- findings (concise bullet strings grounded in the verified claims)
- evidence_and_citations (preserve the verified claims and exact citations)
- confidence_levels (include overall confidence and per-aspect notes)
- contradictory_findings
- unresolved_questions
- limitations
- conclusion

CRITICAL RULE: Never fabricate citations or invent facts outside the verified ResearchOutput.
Return ONLY valid JSON matching ResearchReport."""


class ReportAgent:
    """Independent agent that compiles the final structured research brief."""

    name = "ReportAgent"

    def __init__(self, ollama: OllamaService, max_retries: int = 2) -> None:
        self.ollama = ollama
        self.max_retries = max_retries

    async def run(
        self,
        workflow_id: str,
        research_question: str,
        research_output: ResearchOutput,
        critic_evaluation: CriticEvaluation,
        plan: Optional[ResearchPlan] = None,
        failure_sim: FailureSimulationConfig | None = None,
        demo_mode: bool = False,
    ) -> ResearchReport:
        """Generate a validated ResearchReport and render its Markdown body."""
        sim = failure_sim or FailureSimulationConfig()

        if demo_mode and not (sim.enabled and (sim.simulate_ollama_failure or sim.simulate_malformed_agent_output)):
            report = DemoAgentService.build_demo_report(
                workflow_id=workflow_id,
                research_question=research_question,
                plan=plan,
                research_output=research_output,
                critic_evaluation=critic_evaluation,
            )
        else:
            user_prompt = (
                f"Research Question: {research_question}\n\n"
                f"Verified Claims:\n{json.dumps([c.model_dump() for c in research_output.claims], indent=2)}\n\n"
                f"Critic Evaluation:\n{critic_evaluation.model_dump_json(indent=2)}\n\n"
                f"Missing Evidence: {json.dumps(research_output.missing_evidence)}\n"
                f"Contradictions: {json.dumps(critic_evaluation.contradictions)}\n\n"
                "Produce a structured ResearchReport JSON."
            )
            report = await self.ollama.generate_structured(
                system_prompt=REPORTER_SYSTEM_PROMPT,
                user_prompt=user_prompt,
                response_model=ResearchReport,
                max_retries=self.max_retries,
                simulate_failure=sim.enabled and sim.simulate_ollama_failure,
                simulate_malformed=sim.enabled and sim.simulate_malformed_agent_output,
            )

        # Ensure citations, objectives, and confidence reflect verified ground truth
        if plan and not report.research_objectives:
            report.research_objectives = list(plan.objectives)
        if research_output.claims:
            report.evidence_and_citations = research_output.claims
        report.confidence_levels["overall"] = critic_evaluation.confidence_score
        if critic_evaluation.contradictions and not report.contradictory_findings:
            report.contradictory_findings = list(critic_evaluation.contradictions)
        if not report.title:
            report.title = f"Research Brief: {research_question[:80]}"

        report.markdown_content = ReportService.render_markdown(report, workflow_id=workflow_id)
        return ResearchReport.model_validate(report.model_dump())
