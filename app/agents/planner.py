"""Planner Agent: decomposes the research question and selects MCP tools."""

from __future__ import annotations

import logging
from typing import Any

from app.database.models import ResearchPlan
from app.services.demo_service import DemoAgentService
from app.services.ollama_service import OllamaService

logger = logging.getLogger(__name__)

PLANNER_SYSTEM_PROMPT = """You are the independent Planner Agent in a multi-agent AI research review system.
Your responsibilities:
1. Analyze the user's research question carefully.
2. Define clear, measurable research objectives.
3. Break the question into 3 to 5 focused subtasks suitable for semantic search in a local AI research knowledge base.
4. Select appropriate MCP tools from the available toolset:
   - Read-only tools: search_knowledge_base, get_document_section
   - Gated write tools (only used downstream for approvals/saving): request_human_approval, save_research_report
5. Define strict evidence requirements and completion criteria.
6. Avoid unnecessary agent calls or redundant subtasks.

SECURITY RULE: Never invent facts or citations. Output ONLY valid JSON matching the ResearchPlan schema."""


class PlannerAgent:
    """Independent agent that creates a validated ResearchPlan."""

    name = "PlannerAgent"

    def __init__(self, ollama: OllamaService, max_retries: int = 2) -> None:
        self.ollama = ollama
        self.max_retries = max_retries

    async def run(
        self,
        research_question: str,
        available_tools: list[dict[str, Any]],
        demo_mode: bool = False,
        simulate_malformed: bool = False,
        simulate_ollama_failure: bool = False,
    ) -> ResearchPlan:
        """Analyze the question and produce a Pydantic-validated ResearchPlan."""
        if demo_mode and not simulate_malformed and not simulate_ollama_failure:
            plan = DemoAgentService.build_demo_plan(research_question, available_tools)
            return ResearchPlan.model_validate(plan.model_dump())

        tool_summary = ", ".join(t["name"] for t in available_tools) if available_tools else (
            "search_knowledge_base, get_document_section, request_human_approval, save_research_report"
        )
        user_prompt = (
            f"Research Question: {research_question}\n\n"
            f"Discovered MCP Tools: {tool_summary}\n\n"
            "Generate a concise, high-precision research plan as JSON."
        )
        plan = await self.ollama.generate_structured(
            system_prompt=PLANNER_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            response_model=ResearchPlan,
            max_retries=self.max_retries,
            simulate_failure=simulate_ollama_failure,
            simulate_malformed=simulate_malformed,
        )
        # Ensure research_question matches verbatim and read tools are prioritized
        plan.research_question = research_question
        if not plan.selected_tools:
            plan.selected_tools = ["search_knowledge_base", "get_document_section"]
        if not plan.subtasks:
            plan.subtasks = [research_question]
        if not plan.objectives:
            plan.objectives = [f"Retrieve grounded evidence answering: {research_question}"]
        if not plan.completion_criteria:
            plan.completion_criteria = [
                "All major claims backed by exact document name, page number, and chunk ID",
                "Critic Agent passes verification above configured confidence threshold",
            ]
        return ResearchPlan.model_validate(plan.model_dump())
