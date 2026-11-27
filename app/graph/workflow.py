"""LangGraph state machine orchestration with SQLite persistence, SSE events, and resume."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, Awaitable, Callable, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.critic import CriticAgent
from app.agents.planner import PlannerAgent
from app.agents.reporter import ReportAgent
from app.agents.researcher import ResearchAgent
from app.config import Settings
from app.database.models import (
    ApprovalDecision,
    ApprovalType,
    CriticDecision,
    CriticEvaluation,
    ExecutionTraceEntry,
    FailureSimulationConfig,
    MCPTraceEntry,
    ResearchOutput,
    ResearchPlan,
    ResearchReport,
    WorkflowRecord,
    WorkflowStatus,
    utc_now_iso,
)
from app.database.repository import ResearchRepository
from app.graph.state import ResearchGraphState
from app.graph.transitions import validate_transition
from app.mcp.client import MCPClientError, ResearchMCPClient
from app.mcp.schemas import RequestHumanApprovalOutput, SaveResearchReportOutput
from app.services.approval_service import ApprovalService
from app.services.ollama_service import (
    OllamaService,
    OllamaUnavailableError,
    StructuredOutputError,
)

logger = logging.getLogger(__name__)

EventCallback = Callable[[str, dict[str, Any]], Awaitable[None]]


class WorkflowOrchestrator:
    """Compiles and executes the LangGraph multi-agent research review workflow."""

    def __init__(
        self,
        settings: Settings,
        repository: ResearchRepository,
        approval_service: ApprovalService,
        mcp_client: ResearchMCPClient,
        ollama_service: OllamaService,
        event_callback: Optional[EventCallback] = None,
    ) -> None:
        self.settings = settings
        self.repository = repository
        self.approval_service = approval_service
        self.mcp_client = mcp_client
        self.ollama = ollama_service
        self.event_callback = event_callback

        self.planner = PlannerAgent(ollama_service, max_retries=settings.structured_output_max_retries)
        self.researcher = ResearchAgent(
            mcp_client=mcp_client,
            ollama=ollama_service,
            top_k=settings.vector_top_k,
            max_retries=settings.structured_output_max_retries,
        )
        self.critic = CriticAgent(ollama_service, max_retries=settings.structured_output_max_retries)
        self.reporter = ReportAgent(ollama_service, max_retries=settings.structured_output_max_retries)

        self._checkpointer = MemorySaver()
        self.graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(ResearchGraphState)
        builder.add_node("planner", self._node_planner)
        builder.add_node("researcher", self._node_researcher)
        builder.add_node("critic", self._node_critic)
        builder.add_node("human_review_gate", self._node_human_review_gate)
        builder.add_node("safe_refusal", self._node_safe_refusal)
        builder.add_node("reporter", self._node_reporter)
        builder.add_node("publication_approval_gate", self._node_publication_approval_gate)
        builder.add_node("save_report", self._node_save_report)

        builder.add_conditional_edges(
            START,
            self._route_entry,
            {
                "planner": "planner",
                "researcher": "researcher",
                "reporter": "reporter",
                "save_report": "save_report",
            },
        )
        builder.add_edge("planner", "researcher")
        builder.add_edge("researcher", "critic")
        builder.add_conditional_edges(
            "critic",
            self._route_after_critic,
            {
                "revise": "researcher",
                "human_review": "human_review_gate",
                "safe_refusal": "safe_refusal",
                "pass": "reporter",
                "error_end": END,
            },
        )
        builder.add_edge("human_review_gate", END)
        builder.add_edge("safe_refusal", END)
        builder.add_edge("reporter", "publication_approval_gate")
        builder.add_edge("publication_approval_gate", END)
        builder.add_edge("save_report", END)

        return builder.compile(checkpointer=self._checkpointer)

    @staticmethod
    def _route_entry(state: ResearchGraphState) -> str:
        target = state.get("resume_from_node") or "planner"
        if target in {"planner", "researcher", "reporter", "save_report"}:
            return target
        return "planner"

    @staticmethod
    def _route_after_critic(state: ResearchGraphState) -> str:
        status = state.get("status", "")
        if status == WorkflowStatus.FAILED.value:
            return "error_end"
        if state.get("is_unsupported_refusal"):
            return "safe_refusal"
        critic_raw = state.get("critic_evaluation") or {}
        decision = critic_raw.get("decision", CriticDecision.HUMAN_REVIEW.value)
        revision_count = int(state.get("revision_count", 0))
        max_revisions = int(state.get("max_revision_cycles", 2))
        iteration_count = int(state.get("iteration_count", 0))
        max_iterations = int(state.get("max_graph_iterations", 12))

        if iteration_count >= max_iterations:
            return "human_review"
        if decision == CriticDecision.PASS.value:
            return "pass"
        if decision == CriticDecision.REVISE.value and revision_count < max_revisions:
            return "revise"
        return "human_review"

    async def _emit(self, workflow_id: str, event_type: str, payload: dict[str, Any]) -> None:
        if self.event_callback is not None:
            try:
                await self.event_callback(event_type, {"workflow_id": workflow_id, **payload})
            except Exception as exc:
                logger.debug("Event callback failed: %s", exc)

    def _state_to_record(self, state: ResearchGraphState) -> WorkflowRecord:
        return WorkflowRecord(
            workflow_id=state["workflow_id"],
            research_question=state["research_question"],
            execution_mode=state.get("execution_mode", "demo"),
            status=WorkflowStatus(state.get("status", WorkflowStatus.PENDING.value)),
            confidence_threshold=float(state.get("confidence_threshold", 0.70)),
            max_revision_cycles=int(state.get("max_revision_cycles", 2)),
            revision_count=int(state.get("revision_count", 0)),
            iteration_count=int(state.get("iteration_count", 0)),
            agent_call_count=int(state.get("agent_call_count", 0)),
            total_execution_ms=float(state.get("total_execution_ms", 0.0)),
            failure_simulation=FailureSimulationConfig.model_validate(
                state.get("failure_simulation") or {}
            ),
            plan=ResearchPlan.model_validate(state["plan"]) if state.get("plan") else None,
            research_output=(
                ResearchOutput.model_validate(state["research_output"])
                if state.get("research_output")
                else None
            ),
            critic_evaluation=(
                CriticEvaluation.model_validate(state["critic_evaluation"])
                if state.get("critic_evaluation")
                else None
            ),
            report=ResearchReport.model_validate(state["report"]) if state.get("report") else None,
            revision_history=list(state.get("revision_history") or []),
            execution_trace=[
                ExecutionTraceEntry.model_validate(e) for e in (state.get("execution_trace") or [])
            ],
            mcp_trace=[MCPTraceEntry.model_validate(t) for t in (state.get("mcp_trace") or [])],
            discovered_tools=list(state.get("discovered_tools") or []),
            current_approval_id=state.get("current_approval_id"),
            saved_report_id=state.get("saved_report_id"),
            refusal_message=state.get("refusal_message"),
            error_message=state.get("error_message"),
            checkpoint_node=state.get("checkpoint_node"),
        )

    def _record_to_state(
        self,
        record: WorkflowRecord,
        resume_from_node: Optional[str] = None,
        reviewer_comments: Optional[str] = None,
    ) -> ResearchGraphState:
        return ResearchGraphState(
            workflow_id=record.workflow_id,
            research_question=record.research_question,
            execution_mode=record.execution_mode,
            status=record.status.value,
            confidence_threshold=record.confidence_threshold,
            max_revision_cycles=record.max_revision_cycles,
            max_graph_iterations=self.settings.max_graph_iterations,
            revision_count=record.revision_count,
            iteration_count=record.iteration_count,
            agent_call_count=record.agent_call_count,
            total_execution_ms=record.total_execution_ms,
            resume_from_node=resume_from_node,
            revision_feedback=reviewer_comments,
            reviewer_comments=reviewer_comments,
            failure_simulation=record.failure_simulation.model_dump(),
            plan=record.plan.model_dump() if record.plan else None,
            research_output=record.research_output.model_dump() if record.research_output else None,
            critic_evaluation=(
                record.critic_evaluation.model_dump() if record.critic_evaluation else None
            ),
            report=record.report.model_dump() if record.report else None,
            discovered_tools=record.discovered_tools,
            revision_history=record.revision_history,
            execution_trace=[e.model_dump() for e in record.execution_trace],
            mcp_trace=[t.model_dump() for t in record.mcp_trace],
            current_approval_id=record.current_approval_id,
            saved_report_id=record.saved_report_id,
            refusal_message=record.refusal_message,
            error_message=record.error_message,
            checkpoint_node=record.checkpoint_node,
            is_unsupported_refusal=False,
        )

    async def _persist_and_notify(self, state: ResearchGraphState, step_message: str) -> None:
        record = self._state_to_record(state)
        logger.info(
            "[%s] status=%s checkpoint=%s | %s",
            record.workflow_id,
            record.status.value,
            record.checkpoint_node,
            step_message,
        )
        self.repository.save_workflow(record)
        await self._emit(
            record.workflow_id,
            "workflow_update",
            {
                "status": record.status.value,
                "checkpoint_node": record.checkpoint_node,
                "message": step_message,
                "agent_call_count": record.agent_call_count,
                "revision_count": record.revision_count,
                "total_execution_ms": record.total_execution_ms,
            },
        )

    @staticmethod
    def _append_trace(
        state: ResearchGraphState,
        step: str,
        agent: str,
        status: str,
        message: str,
        duration_ms: Optional[float] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> list[dict[str, Any]]:
        traces = list(state.get("execution_trace") or [])
        traces.append(
            ExecutionTraceEntry(
                step=step,
                agent=agent,
                status=status,
                message=message,
                duration_ms=duration_ms,
                metadata=metadata or {},
            ).model_dump()
        )
        return traces

    # ------------------------------------------------------------------
    # LangGraph Nodes
    # ------------------------------------------------------------------
    async def _node_planner(self, state: ResearchGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        current = WorkflowStatus(state.get("status", WorkflowStatus.PENDING.value))
        validate_transition(current, WorkflowStatus.PLANNING)
        sim = FailureSimulationConfig.model_validate(state.get("failure_simulation") or {})

        tools = list(state.get("discovered_tools") or [])
        if not tools:
            try:
                tools = await self.mcp_client.discover_tools()
            except Exception as exc:
                logger.warning("Pre-planning MCP tool discovery fallback: %s", exc)

        demo_mode = state.get("execution_mode", "demo") == "demo"
        try:
            plan = await self.planner.run(
                research_question=state["research_question"],
                available_tools=tools,
                demo_mode=demo_mode,
                simulate_malformed=sim.enabled and sim.simulate_malformed_agent_output,
                simulate_ollama_failure=sim.enabled and sim.simulate_ollama_failure,
            )
        except (OllamaUnavailableError, StructuredOutputError) as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            validate_transition(WorkflowStatus.PLANNING, WorkflowStatus.FAILED)
            traces = self._append_trace(
                state,
                step="PLANNER",
                agent=self.planner.name,
                status="FAILED",
                message=str(exc),
                duration_ms=elapsed,
            )
            out = {
                "status": WorkflowStatus.FAILED.value,
                "error_message": str(exc),
                "execution_trace": traces,
                "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
                "iteration_count": int(state.get("iteration_count", 0)) + 1,
                "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
                "checkpoint_node": "PLANNER_FAILED",
            }
            await self._persist_and_notify({**state, **out}, str(exc))
            return out

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        traces = self._append_trace(
            state,
            step="PLANNER",
            agent=self.planner.name,
            status="COMPLETED",
            message=f"Generated plan with {len(plan.subtasks)} subtasks.",
            duration_ms=elapsed,
        )
        out = {
            "status": WorkflowStatus.PLANNING.value,
            "plan": plan.model_dump(),
            "discovered_tools": tools,
            "execution_trace": traces,
            "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
            "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
            "checkpoint_node": "PLANNER",
        }
        await self._persist_and_notify({**state, **out}, "Planner Agent completed research plan.")
        return out

    async def _node_researcher(self, state: ResearchGraphState) -> dict[str, Any]:
        if state.get("status") == WorkflowStatus.FAILED.value:
            return {}

        started = time.perf_counter()
        current = WorkflowStatus(state.get("status", WorkflowStatus.PLANNING.value))
        validate_transition(current, WorkflowStatus.RESEARCHING)

        iteration_count = int(state.get("iteration_count", 0))
        max_iterations = int(state.get("max_graph_iterations", 12))
        if iteration_count >= max_iterations:
            raise RuntimeError(f"Maximum graph iterations ({max_iterations}) reached")

        plan = ResearchPlan.model_validate(state["plan"])
        sim = FailureSimulationConfig.model_validate(state.get("failure_simulation") or {})
        revision_feedback = state.get("revision_feedback")

        # Update status to RESEARCHING before running
        await self._persist_and_notify(
            {**state, "status": WorkflowStatus.RESEARCHING.value, "checkpoint_node": "RESEARCHING"},
            "Research Agent querying MCP knowledge base...",
        )

        demo_mode = state.get("execution_mode", "demo") == "demo"
        try:
            research_out, new_mcp_traces, discovered = await self.researcher.run(
                plan=plan,
                revision_feedback=revision_feedback,
                failure_sim=sim,
                demo_mode=demo_mode,
            )
        except (MCPClientError, OllamaUnavailableError, StructuredOutputError, Exception) as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            mcp_traces = list(state.get("mcp_trace") or [])
            if isinstance(exc, MCPClientError) and exc.trace is not None:
                mcp_traces.append(exc.trace.model_dump())

            # Graceful failure recovery: pause for human review on MCP failure or mark FAILED on LLM failure
            if isinstance(exc, MCPClientError):
                validate_transition(WorkflowStatus.RESEARCHING, WorkflowStatus.PAUSED_HUMAN_REVIEW)
                approval = self.approval_service.create_approval_request(
                    workflow_id=state["workflow_id"],
                    approval_type=ApprovalType.HUMAN_REVIEW,
                    reason=f"MCP tool failure after retries: {exc}",
                    supporting_details={"error": str(exc), "checkpoint": "RESEARCHER"},
                )
                traces = self._append_trace(
                    state,
                    step="RESEARCH",
                    agent=self.researcher.name,
                    status="MCP_ERROR_PAUSED",
                    message=f"Paused safely due to MCP failure: {exc}",
                    duration_ms=elapsed,
                )
                out = {
                    "status": WorkflowStatus.PAUSED_HUMAN_REVIEW.value,
                    "current_approval_id": approval.approval_id,
                    "error_message": str(exc),
                    "mcp_trace": mcp_traces,
                    "execution_trace": traces,
                    "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
                    "iteration_count": iteration_count + 1,
                    "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
                    "checkpoint_node": "RESEARCH_PAUSED_MCP_FAILURE",
                }
                await self._persist_and_notify({**state, **out}, "Workflow paused safely after MCP failure.")
                return out

            validate_transition(WorkflowStatus.RESEARCHING, WorkflowStatus.FAILED)
            traces = self._append_trace(
                state,
                step="RESEARCH",
                agent=self.researcher.name,
                status="FAILED",
                message=str(exc),
                duration_ms=elapsed,
            )
            out = {
                "status": WorkflowStatus.FAILED.value,
                "error_message": str(exc),
                "mcp_trace": mcp_traces,
                "execution_trace": traces,
                "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
                "iteration_count": iteration_count + 1,
                "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
                "checkpoint_node": "RESEARCH_FAILED",
            }
            await self._persist_and_notify({**state, **out}, str(exc))
            return out

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        mcp_traces = list(state.get("mcp_trace") or []) + [t.model_dump() for t in new_mcp_traces]
        traces = self._append_trace(
            state,
            step="RESEARCH",
            agent=self.researcher.name,
            status="COMPLETED",
            message=(
                f"Collected {len(research_out.claims)} grounded claims from "
                f"{len(research_out.retrieved_chunks)} chunks (confidence={research_out.overall_confidence:.2f})."
            ),
            duration_ms=elapsed,
        )
        out = {
            "status": WorkflowStatus.RESEARCHING.value,
            "research_output": research_out.model_dump(),
            "discovered_tools": discovered or list(state.get("discovered_tools") or []),
            "mcp_trace": mcp_traces,
            "execution_trace": traces,
            "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
            "iteration_count": iteration_count + 1,
            "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
            "checkpoint_node": "RESEARCHER",
            "resume_from_node": None,
        }
        await self._persist_and_notify({**state, **out}, "Research Agent gathered cited evidence.")
        return out

    async def _node_critic(self, state: ResearchGraphState) -> dict[str, Any]:
        if state.get("status") in {WorkflowStatus.FAILED.value, WorkflowStatus.PAUSED_HUMAN_REVIEW.value}:
            return {}

        started = time.perf_counter()
        current = WorkflowStatus(state.get("status", WorkflowStatus.RESEARCHING.value))
        validate_transition(current, WorkflowStatus.CRITIQUE)

        research_out = ResearchOutput.model_validate(state["research_output"])
        revision_count = int(state.get("revision_count", 0))
        max_revisions = int(state.get("max_revision_cycles", 2))
        threshold = float(state.get("confidence_threshold", 0.70))
        sim = FailureSimulationConfig.model_validate(state.get("failure_simulation") or {})

        demo_mode = state.get("execution_mode", "demo") == "demo"
        try:
            evaluation, is_refusal = await self.critic.run(
                research_question=state["research_question"],
                research_output=research_out,
                confidence_threshold=threshold,
                revision_count=revision_count,
                max_revision_cycles=max_revisions,
                failure_sim=sim,
                demo_mode=demo_mode,
            )
        except (OllamaUnavailableError, StructuredOutputError) as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            validate_transition(WorkflowStatus.CRITIQUE, WorkflowStatus.FAILED)
            traces = self._append_trace(
                state,
                step="CRITIC",
                agent=self.critic.name,
                status="FAILED",
                message=str(exc),
                duration_ms=elapsed,
            )
            out = {
                "status": WorkflowStatus.FAILED.value,
                "error_message": str(exc),
                "execution_trace": traces,
                "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
                "iteration_count": int(state.get("iteration_count", 0)) + 1,
                "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
                "checkpoint_node": "CRITIC_FAILED",
            }
            await self._persist_and_notify({**state, **out}, str(exc))
            return out

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        next_revision_count = revision_count
        next_status = WorkflowStatus.CRITIQUE
        revision_history = list(state.get("revision_history") or [])

        if not is_refusal and evaluation.decision == CriticDecision.REVISE and revision_count < max_revisions:
            validate_transition(WorkflowStatus.CRITIQUE, WorkflowStatus.REVISING)
            next_status = WorkflowStatus.REVISING
            next_revision_count += 1
            revision_history.append(
                {
                    "cycle": next_revision_count,
                    "timestamp": utc_now_iso(),
                    "confidence_score": evaluation.confidence_score,
                    "feedback": evaluation.feedback,
                    "fabricated_citations": evaluation.fabricated_citations,
                    "unsupported_conclusions": evaluation.unsupported_conclusions,
                }
            )

        traces = self._append_trace(
            state,
            step="CRITIC",
            agent=self.critic.name,
            status=evaluation.decision.value,
            message=(
                f"Decision={evaluation.decision.value}, confidence={evaluation.confidence_score:.2f}, "
                f"contradictions={len(evaluation.contradictions)}, refusal={is_refusal}"
            ),
            duration_ms=elapsed,
        )
        out = {
            "status": next_status.value,
            "critic_evaluation": evaluation.model_dump(),
            "revision_count": next_revision_count,
            "revision_history": revision_history,
            "revision_feedback": evaluation.feedback if next_status == WorkflowStatus.REVISING else state.get("revision_feedback"),
            "is_unsupported_refusal": is_refusal,
            "execution_trace": traces,
            "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
            "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
            "checkpoint_node": "CRITIC",
        }
        await self._persist_and_notify(
            {**state, **out},
            f"Critic Agent decided {evaluation.decision.value} (confidence={evaluation.confidence_score:.2f}).",
        )
        return out

    async def _node_human_review_gate(self, state: ResearchGraphState) -> dict[str, Any]:
        if state.get("status") == WorkflowStatus.PAUSED_HUMAN_REVIEW.value and state.get("current_approval_id"):
            return {}

        started = time.perf_counter()
        current = WorkflowStatus(state.get("status", WorkflowStatus.CRITIQUE.value))
        validate_transition(current, WorkflowStatus.PAUSED_HUMAN_REVIEW)

        critic_eval = CriticEvaluation.model_validate(state["critic_evaluation"])
        research_out = ResearchOutput.model_validate(state["research_output"])
        reason = critic_eval.approval_reason or critic_eval.feedback or "Human review required before reporting."
        details = {
            "confidence_score": critic_eval.confidence_score,
            "contradictions": critic_eval.contradictions,
            "unsupported_conclusions": critic_eval.unsupported_conclusions,
            "fabricated_citations": critic_eval.fabricated_citations,
            "supporting_claims": [c.model_dump() for c in research_out.claims[:5]],
        }

        approval_out, mcp_trace = await self.mcp_client.call_tool(
            tool_name="request_human_approval",
            arguments={
                "workflow_id": state["workflow_id"],
                "approval_type": ApprovalType.HUMAN_REVIEW.value,
                "reason": reason,
                "supporting_details": details,
            },
            output_model=RequestHumanApprovalOutput,
        )

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        mcp_traces = list(state.get("mcp_trace") or []) + [mcp_trace.model_dump()]
        traces = self._append_trace(
            state,
            step="HUMAN_REVIEW_GATE",
            agent="Orchestrator",
            status="PAUSED",
            message=f"Paused for human approval ({approval_out.approval_id}): {reason}",
            duration_ms=elapsed,
        )
        out = {
            "status": WorkflowStatus.PAUSED_HUMAN_REVIEW.value,
            "current_approval_id": approval_out.approval_id,
            "mcp_trace": mcp_traces,
            "execution_trace": traces,
            "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
            "checkpoint_node": "HUMAN_REVIEW_GATE",
        }
        await self._persist_and_notify({**state, **out}, f"Paused awaiting human approval ({approval_out.approval_id}).")
        return out

    async def _node_safe_refusal(self, state: ResearchGraphState) -> dict[str, Any]:
        current = WorkflowStatus(state.get("status", WorkflowStatus.CRITIQUE.value))
        validate_transition(current, WorkflowStatus.INSUFFICIENT_EVIDENCE)
        critic_eval = CriticEvaluation.model_validate(state["critic_evaluation"])
        refusal_msg = (
            "Insufficient Evidence: Local knowledge base lacks grounded evidence to answer "
            f"'{state['research_question']}' without fabrication. Details: {critic_eval.feedback}"
        )
        traces = self._append_trace(
            state,
            step="INSUFFICIENT_EVIDENCE",
            agent=self.critic.name,
            status="INSUFFICIENT_EVIDENCE",
            message=refusal_msg,
        )
        out = {
            "status": WorkflowStatus.INSUFFICIENT_EVIDENCE.value,
            "refusal_message": refusal_msg,
            "execution_trace": traces,
            "checkpoint_node": "INSUFFICIENT_EVIDENCE",
        }
        await self._persist_and_notify({**state, **out}, refusal_msg)
        return out

    async def _node_reporter(self, state: ResearchGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        current = WorkflowStatus(state.get("status", WorkflowStatus.CRITIQUE.value))
        validate_transition(current, WorkflowStatus.REPORTING)

        research_out = ResearchOutput.model_validate(state["research_output"])
        critic_eval = CriticEvaluation.model_validate(state["critic_evaluation"])
        sim = FailureSimulationConfig.model_validate(state.get("failure_simulation") or {})

        plan = ResearchPlan.model_validate(state["plan"]) if state.get("plan") else None
        demo_mode = state.get("execution_mode", "demo") == "demo"
        try:
            report = await self.reporter.run(
                workflow_id=state["workflow_id"],
                research_question=state["research_question"],
                research_output=research_out,
                critic_evaluation=critic_eval,
                plan=plan,
                failure_sim=sim,
                demo_mode=demo_mode,
            )
            if state.get("reviewer_comments"):
                report.limitations.append(f"Reviewer note incorporated: {state['reviewer_comments']}")
                report.markdown_content = (
                    f"{report.markdown_content}\n\n## Reviewer Guidance\n- {state['reviewer_comments']}\n"
                )
        except (OllamaUnavailableError, StructuredOutputError) as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            validate_transition(WorkflowStatus.REPORTING, WorkflowStatus.FAILED)
            traces = self._append_trace(
                state,
                step="REPORT",
                agent=self.reporter.name,
                status="FAILED",
                message=str(exc),
                duration_ms=elapsed,
            )
            out = {
                "status": WorkflowStatus.FAILED.value,
                "error_message": str(exc),
                "execution_trace": traces,
                "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
                "iteration_count": int(state.get("iteration_count", 0)) + 1,
                "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
                "checkpoint_node": "REPORT_FAILED",
            }
            await self._persist_and_notify({**state, **out}, str(exc))
            return out

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        traces = self._append_trace(
            state,
            step="REPORT",
            agent=self.reporter.name,
            status="COMPLETED",
            message=f"Generated draft research brief '{report.title}'.",
            duration_ms=elapsed,
        )
        out = {
            "status": WorkflowStatus.REPORTING.value,
            "report": report.model_dump(),
            "execution_trace": traces,
            "agent_call_count": int(state.get("agent_call_count", 0)) + 1,
            "iteration_count": int(state.get("iteration_count", 0)) + 1,
            "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
            "checkpoint_node": "REPORTER",
            "resume_from_node": None,
        }
        await self._persist_and_notify({**state, **out}, "Report Agent drafted brief; requesting publication approval.")
        return out

    async def _node_publication_approval_gate(self, state: ResearchGraphState) -> dict[str, Any]:
        if state.get("status") == WorkflowStatus.FAILED.value:
            return {}

        started = time.perf_counter()
        current = WorkflowStatus(state.get("status", WorkflowStatus.REPORTING.value))
        validate_transition(current, WorkflowStatus.PAUSED_PUBLICATION_APPROVAL)

        report = ResearchReport.model_validate(state["report"])
        critic_eval = CriticEvaluation.model_validate(state["critic_evaluation"])
        approval_out, mcp_trace = await self.mcp_client.call_tool(
            tool_name="request_human_approval",
            arguments={
                "workflow_id": state["workflow_id"],
                "approval_type": ApprovalType.PUBLICATION_APPROVAL.value,
                "reason": "Final research report is ready for explicit human publication approval.",
                "supporting_details": {
                    "title": report.title,
                    "confidence_score": critic_eval.confidence_score,
                    "contradictions": report.contradictory_findings,
                    "citation_count": len(report.evidence_and_citations),
                    "executive_summary": report.executive_summary[:500],
                },
            },
            output_model=RequestHumanApprovalOutput,
        )

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        mcp_traces = list(state.get("mcp_trace") or []) + [mcp_trace.model_dump()]
        traces = self._append_trace(
            state,
            step="PUBLICATION_APPROVAL_GATE",
            agent="Orchestrator",
            status="PAUSED",
            message=f"Awaiting explicit human publication approval ({approval_out.approval_id}).",
            duration_ms=elapsed,
        )
        out = {
            "status": WorkflowStatus.PAUSED_PUBLICATION_APPROVAL.value,
            "current_approval_id": approval_out.approval_id,
            "mcp_trace": mcp_traces,
            "execution_trace": traces,
            "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
            "checkpoint_node": "PUBLICATION_APPROVAL_GATE",
        }
        await self._persist_and_notify(
            {**state, **out},
            f"Paused awaiting publication approval ({approval_out.approval_id}).",
        )
        return out

    async def _node_save_report(self, state: ResearchGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        current = WorkflowStatus(state.get("status", WorkflowStatus.PAUSED_PUBLICATION_APPROVAL.value))
        validate_transition(current, WorkflowStatus.COMPLETED)

        report = ResearchReport.model_validate(state["report"])
        critic_eval = CriticEvaluation.model_validate(state["critic_evaluation"])
        approval_id = state.get("current_approval_id") or ""

        try:
            saved_out, mcp_trace = await self.mcp_client.call_tool(
                tool_name="save_research_report",
                arguments={
                    "workflow_id": state["workflow_id"],
                    "title": report.title,
                    "report_content": report.markdown_content,
                    "citations": [c.model_dump() for c in report.evidence_and_citations],
                    "approval_reference": approval_id,
                    "confidence_score": critic_eval.confidence_score,
                },
                output_model=SaveResearchReportOutput,
            )
        except MCPClientError as exc:
            elapsed = round((time.perf_counter() - started) * 1000.0, 2)
            mcp_traces = list(state.get("mcp_trace") or [])
            if exc.trace is not None:
                mcp_traces.append(exc.trace.model_dump())
            validate_transition(WorkflowStatus.PAUSED_PUBLICATION_APPROVAL, WorkflowStatus.FAILED)
            traces = self._append_trace(
                state,
                step="SAVE_REPORT",
                agent="Orchestrator",
                status="FAILED",
                message=f"Rejected saving report: {exc}",
                duration_ms=elapsed,
            )
            out = {
                "status": WorkflowStatus.FAILED.value,
                "error_message": str(exc),
                "mcp_trace": mcp_traces,
                "execution_trace": traces,
                "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
                "checkpoint_node": "SAVE_REPORT_FAILED",
            }
            await self._persist_and_notify({**state, **out}, f"Save report failed: {exc}")
            return out

        elapsed = round((time.perf_counter() - started) * 1000.0, 2)
        mcp_traces = list(state.get("mcp_trace") or []) + [mcp_trace.model_dump()]
        traces = self._append_trace(
            state,
            step="SAVE_REPORT",
            agent="Orchestrator",
            status="COMPLETED",
            message=f"Saved approved report '{saved_out.report_id}' via MCP tool.",
            duration_ms=elapsed,
        )
        out = {
            "status": WorkflowStatus.COMPLETED.value,
            "saved_report_id": saved_out.report_id,
            "mcp_trace": mcp_traces,
            "execution_trace": traces,
            "total_execution_ms": round(float(state.get("total_execution_ms", 0.0)) + elapsed, 2),
            "checkpoint_node": "COMPLETED",
            "resume_from_node": None,
        }
        await self._persist_and_notify({**state, **out}, f"Report '{saved_out.report_id}' published and saved.")
        return out

    # ------------------------------------------------------------------
    # Public Execution & Resume API
    # ------------------------------------------------------------------
    async def run_new_workflow(self, record: WorkflowRecord) -> WorkflowRecord:
        """Start executing a new workflow from START -> PLANNER."""
        self.repository.save_workflow(record)
        initial_state = self._record_to_state(record, resume_from_node="planner")
        config = {"configurable": {"thread_id": f"{record.workflow_id}_run_{int(time.time() * 1000)}"}}
        await self.graph.ainvoke(initial_state, config=config)
        persisted = self.repository.get_workflow(record.workflow_id)
        return persisted or record

    async def resume_workflow(self, workflow_id: str) -> WorkflowRecord:
        """Resume a paused workflow from SQLite based on its latest human approval decision."""
        record = self.repository.get_workflow(workflow_id)
        if record is None:
            raise KeyError(f"Workflow not found: {workflow_id}")

        if record.status not in {
            WorkflowStatus.PAUSED_HUMAN_REVIEW,
            WorkflowStatus.PAUSED_PUBLICATION_APPROVAL,
        }:
            raise ValueError(f"Workflow {workflow_id} is in state {record.status.value} and cannot resume.")

        if not record.current_approval_id:
            raise ValueError(f"Workflow {workflow_id} has no associated approval request.")

        approval = self.repository.get_approval(record.current_approval_id)
        if approval is None:
            raise KeyError(f"Approval record {record.current_approval_id} missing.")
        if approval.status == ApprovalDecision.PENDING:
            raise ValueError("Cannot resume workflow while approval decision is still PENDING.")

        if approval.status == ApprovalDecision.REJECT:
            validate_transition(record.status, WorkflowStatus.REJECTED)
            record.status = WorkflowStatus.REJECTED
            record.checkpoint_node = "REJECTED_BY_HUMAN"
            record.execution_trace.append(
                ExecutionTraceEntry(
                    step="HUMAN_DECISION",
                    agent="HumanReviewer",
                    status="REJECT",
                    message=f"Workflow rejected by reviewer ({approval.approval_id}): {approval.reviewer_comments or 'No comment'}",
                )
            )
            self.repository.save_workflow(record)
            await self._emit(workflow_id, "workflow_update", {"status": record.status.value, "message": "Rejected by reviewer."})
            return record

        # Determine resumption node from approval type and decision
        if record.status == WorkflowStatus.PAUSED_HUMAN_REVIEW:
            if approval.status == ApprovalDecision.APPROVE:
                if record.research_output and record.critic_evaluation:
                    validate_transition(WorkflowStatus.PAUSED_HUMAN_REVIEW, WorkflowStatus.REPORTING)
                    record.execution_trace.append(
                        ExecutionTraceEntry(
                            step="HUMAN_DECISION",
                            agent="HumanReviewer",
                            status="APPROVE",
                            message=f"Reviewer approved proceeding to report ({approval.approval_id}).",
                        )
                    )
                    resume_node = "reporter"
                else:
                    # Resuming from an MCP failure pause before research completed
                    validate_transition(WorkflowStatus.PAUSED_HUMAN_REVIEW, WorkflowStatus.RESEARCHING)
                    record.error_message = None
                    record.failure_simulation.simulate_mcp_timeout = False
                    record.failure_simulation.simulate_malformed_mcp_response = False
                    record.execution_trace.append(
                        ExecutionTraceEntry(
                            step="HUMAN_DECISION",
                            agent="HumanReviewer",
                            status="APPROVE",
                            message=f"Reviewer approved retrying ResearchAgent after MCP pause ({approval.approval_id}).",
                        )
                    )
                    resume_node = "researcher"
            else:
                # REQUEST_CHANGES -> send back to Research Agent with reviewer guidance
                validate_transition(WorkflowStatus.PAUSED_HUMAN_REVIEW, WorkflowStatus.RESEARCHING)
                record.revision_history.append(
                    {
                        "cycle": record.revision_count + 1,
                        "timestamp": utc_now_iso(),
                        "source": "HumanReviewer",
                        "feedback": approval.reviewer_comments or "Reviewer requested additional evidence.",
                    }
                )
                record.execution_trace.append(
                    ExecutionTraceEntry(
                        step="HUMAN_DECISION",
                        agent="HumanReviewer",
                        status="REQUEST_CHANGES",
                        message=f"Reviewer requested changes: {approval.reviewer_comments or 'Refine evidence.'}",
                    )
                )
                # Ensure failure simulation flags don't re-trigger infinitely unless kept intentionally
                resume_node = "researcher"
        else:
            # PAUSED_PUBLICATION_APPROVAL
            if approval.status == ApprovalDecision.APPROVE:
                record.execution_trace.append(
                    ExecutionTraceEntry(
                        step="PUBLICATION_DECISION",
                        agent="HumanReviewer",
                        status="APPROVE",
                        message=f"Publication approved ({approval.approval_id}). Saving report via MCP.",
                    )
                )
                resume_node = "save_report"
            else:
                # REQUEST_CHANGES on final draft -> regenerate report with comments
                validate_transition(WorkflowStatus.PAUSED_PUBLICATION_APPROVAL, WorkflowStatus.REPORTING)
                record.execution_trace.append(
                    ExecutionTraceEntry(
                        step="PUBLICATION_DECISION",
                        agent="HumanReviewer",
                        status="REQUEST_CHANGES",
                        message=f"Reviewer requested report edits: {approval.reviewer_comments or 'Revise report.'}",
                    )
                )
                resume_node = "reporter"

        self.repository.save_workflow(record)
        resume_state = self._record_to_state(
            record,
            resume_from_node=resume_node,
            reviewer_comments=approval.reviewer_comments,
        )
        config = {"configurable": {"thread_id": f"{record.workflow_id}_resume_{int(time.time() * 1000)}"}}
        await self.graph.ainvoke(resume_state, config=config)
        return self.repository.get_workflow(workflow_id) or record
