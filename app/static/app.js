const state = {
  selectedWorkflowId: null,
  selectedReportId: null,
  health: null,
  workflows: [],
  approvals: [],
  reports: [],
};

const PRESETS = {
  normal: "What are the benefits and limitations of Retrieval-Augmented Generation in enterprise AI applications?",
  contradiction: "Compare the advantages and limitations of vector-based retrieval approaches.",
  unsupported: "What is the exact weather on Mars today?",
};

const SECTION_TITLES = {
  dashboard: "System Dashboard",
  "new-research": "New Research Request",
  monitor: "Agent Execution Monitor",
  plan: "Research Plan",
  approvals: "Human Approval Center",
  reports: "Final Reports",
  history: "Workflow History",
};

function escapeHtml(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function statusPillClass(status) {
  if (["COMPLETED", "PASS", "APPROVE", "SUCCESS"].includes(status)) return "status-ok";
  if (["PAUSED_HUMAN_REVIEW", "PAUSED_PUBLICATION_APPROVAL", "PENDING", "REVISING", "REQUEST_CHANGES", "INSUFFICIENT_EVIDENCE"].includes(status)) return "status-warn";
  if (["FAILED", "REJECTED", "REFUSED", "REJECT"].includes(status)) return "status-err";
  if (["PLANNING", "RESEARCHING", "CRITIQUE", "REPORTING"].includes(status)) return "status-info";
  return "status-neutral";
}

function switchSection(name) {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.section === name);
  });
  document.querySelectorAll(".panel-section").forEach((sec) => {
    sec.classList.toggle("active", sec.id === `sec-${name}`);
  });
  document.getElementById("section-title").textContent = SECTION_TITLES[name] || "Dashboard";
}

async function fetchJson(url, options = {}) {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    throw new Error(data.detail || `Request failed (${resp.status})`);
  }
  return data;
}

async function loadHealthAndKB() {
  try {
    const [health, kb] = await Promise.all([
      fetchJson("/api/health"),
      fetchJson("/api/knowledge-base"),
    ]);
    state.health = health;

    document.getElementById("health-app-status").textContent = health.status === "ok" ? "Healthy" : "Degraded";
    const demoPill = document.getElementById("demo-mode-pill");
    if (health.demo_mode) {
      demoPill.textContent = "DEMO MODE ACTIVE";
      demoPill.className = "status-pill status-warn";
    } else {
      demoPill.textContent = "REAL OLLAMA MODE";
      demoPill.className = "status-pill status-info";
    }
    const demoCheckbox = document.getElementById("use-demo-mode");
    if (demoCheckbox && state.health === null) {
      demoCheckbox.checked = Boolean(health.demo_mode);
    }

    document.getElementById("health-ollama-status").textContent = health.ollama.available ? "Connected" : "Unavailable";
    document.getElementById("health-ollama-model").textContent = health.ollama.available
      ? `Model: ${health.ollama.active_model}`
      : (health.ollama.error || "Not connected");

    document.getElementById("health-mcp-status").textContent = health.mcp.available ? "Connected" : "Offline";
    const toolNames = (health.mcp.tools || []).map((t) => t.name).join(", ");
    document.getElementById("health-mcp-tools").textContent = health.mcp.available
      ? `Tools (${health.mcp.tools.length}): ${toolNames}`
      : (health.mcp.error || "MCP unreachable");

    document.getElementById("health-kb-docs").textContent = `${kb.document_count} docs`;
    document.getElementById("health-kb-pages").textContent = `${kb.total_pages} pages / ${kb.total_chunks} chunks`;

    document.getElementById("count-active").textContent = health.counts.active_workflows;
    document.getElementById("count-pending-approvals").textContent = health.counts.pending_approvals;
    document.getElementById("count-reports").textContent = health.counts.completed_reports;

    const badge = document.getElementById("nav-approval-badge");
    badge.textContent = health.counts.pending_approvals;
    badge.classList.toggle("hidden", health.counts.pending_approvals === 0);

    const tbody = document.getElementById("kb-docs-tbody");
    tbody.innerHTML = (kb.documents || []).map((d) => `
      <tr>
        <td><strong>${escapeHtml(d.title || d.document_name)}</strong><br><span class="muted">${escapeHtml(d.document_name)}</span></td>
        <td>${escapeHtml(d.subject)}</td>
        <td>${d.page_count}</td>
        <td>${d.chunk_count}</td>
        <td><span class="muted">${escapeHtml(d.source_url)}</span></td>
      </tr>
    `).join("") || `<tr><td colspan="5" class="muted">No documents indexed yet.</td></tr>`;
  } catch (err) {
    console.error("Failed loading health/KB:", err);
  }
}

async function loadWorkflows() {
  const data = await fetchJson("/api/workflows");
  state.workflows = data.workflows || [];
  if (!state.selectedWorkflowId && state.workflows.length > 0) {
    state.selectedWorkflowId = state.workflows[0].workflow_id;
  }
  renderHistory();
  if (state.selectedWorkflowId) {
    await loadWorkflowDetail(state.selectedWorkflowId);
  }
}

async function loadWorkflowDetail(workflowId) {
  state.selectedWorkflowId = workflowId;
  const data = await fetchJson(`/api/workflows/${workflowId}`);
  const wf = data.workflow;

  document.getElementById("active-wf-banner").textContent = `${wf.workflow_id} [${(wf.execution_mode || "demo").toUpperCase()}] — ${wf.research_question}`;
  const pill = document.getElementById("top-status-pill");
  pill.textContent = wf.status;
  pill.className = `status-pill ${statusPillClass(wf.status)}`;

  document.getElementById("mon-state").textContent = wf.status;
  document.getElementById("mon-checkpoint").textContent = `Checkpoint: ${wf.checkpoint_node || "-"}`;
  document.getElementById("mon-revisions").textContent = `${wf.revision_count} / ${wf.max_revision_cycles}`;
  document.getElementById("mon-agent-calls").textContent = wf.agent_call_count;
  document.getElementById("mon-exec-time").textContent = `${Math.round(wf.total_execution_ms)} ms`;

  document.getElementById("agent-planner-status").textContent = wf.plan ? `Completed (${wf.plan.subtasks.length} subtasks)` : "Waiting";
  document.getElementById("agent-researcher-status").textContent = wf.research_output
    ? `${wf.research_output.claims.length} claims, conf=${wf.research_output.overall_confidence}`
    : "Waiting";
  document.getElementById("agent-critic-status").textContent = wf.critic_evaluation
    ? `${wf.critic_evaluation.decision} (conf=${wf.critic_evaluation.confidence_score})`
    : "Waiting";
  document.getElementById("agent-reporter-status").textContent = wf.report
    ? `Drafted (${wf.saved_report_id ? "Saved" : "Awaiting Approval"})`
    : "Gated";

  const refusalEl = document.getElementById("mon-refusal-banner");
  refusalEl.classList.toggle("hidden", !wf.refusal_message);
  refusalEl.textContent = wf.refusal_message || "";

  const errEl = document.getElementById("mon-error-banner");
  errEl.classList.toggle("hidden", !wf.error_message);
  errEl.textContent = wf.error_message || "";

  const timeline = document.getElementById("execution-timeline");
  timeline.innerHTML = (wf.execution_trace || []).map((e) => `
    <li class="timeline-item">
      <div><strong>${escapeHtml(e.step)}</strong> · <span class="muted">${escapeHtml(e.agent)}</span>
      <span class="status-pill ${statusPillClass(e.status)}">${escapeHtml(e.status)}</span></div>
      <div style="margin-top:4px">${escapeHtml(e.message)}</div>
      <div class="muted" style="margin-top:4px">${escapeHtml(e.timestamp)} ${e.duration_ms != null ? `(${e.duration_ms} ms)` : ""}</div>
    </li>
  `).join("") || `<li class="muted">No execution events yet.</li>`;

  const toolsEl = document.getElementById("mcp-discovered-tools");
  const tools = wf.discovered_tools?.length ? wf.discovered_tools : (state.health?.mcp?.tools || []);
  toolsEl.innerHTML = tools.map((t) => `
    <div class="tool-item">
      <strong>${escapeHtml(t.name)}</strong>
      <span class="status-pill ${t.read_only ? "status-info" : "status-warn"}">${t.read_only ? "READ-ONLY" : "WRITE"}</span>
      <div class="muted" style="margin-top:4px">${escapeHtml(t.description)}</div>
    </div>
  `).join("") || `<div class="muted">No MCP tools discovered yet.</div>`;

  const mcpTbody = document.getElementById("mcp-trace-tbody");
  mcpTbody.innerHTML = (wf.mcp_trace || []).map((t) => `
    <tr>
      <td>${escapeHtml(t.timestamp)}</td>
      <td><code>${escapeHtml(t.tool_name)}</code></td>
      <td><span class="status-pill ${statusPillClass(t.status)}">${escapeHtml(t.status)}</span></td>
      <td>${t.attempts}</td>
      <td>${t.duration_ms} ms</td>
      <td><pre>${escapeHtml(JSON.stringify(t.arguments, null, 2))}</pre></td>
      <td>${t.error ? `<span style="color:#f87171">${escapeHtml(t.error)}</span>` : `<code>${escapeHtml(t.result_preview || "")}</code>`}</td>
    </tr>
  `).join("") || `<tr><td colspan="7" class="muted">No MCP invocations recorded yet.</td></tr>`;

  renderPlan(wf.plan);
}

function renderPlan(plan) {
  const el = document.getElementById("plan-container");
  if (!plan) {
    el.innerHTML = `<div class="empty-state">No research plan generated for this workflow yet.</div>`;
    return;
  }
  el.innerHTML = `
    <p><strong>Question:</strong> ${escapeHtml(plan.research_question)}</p>
    <h4>Objectives</h4>
    <ul>${(plan.objectives || []).map((o) => `<li>${escapeHtml(o)}</li>`).join("")}</ul>
    <h4>Subtasks</h4>
    <ul>${(plan.subtasks || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("")}</ul>
    <h4>Selected MCP Tools</h4>
    <p>${(plan.selected_tools || []).map((t) => `<code>${escapeHtml(t)}</code>`).join(", ")}</p>
    <h4>Completion Criteria</h4>
    <ul>${(plan.completion_criteria || []).map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul>
  `;
}

async function loadApprovals() {
  const data = await fetchJson("/api/approvals");
  state.approvals = data.approvals || [];
  const el = document.getElementById("approvals-container");

  el.innerHTML = state.approvals.map((a) => {
    const details = a.supporting_details || {};
    const isPending = a.status === "PENDING";
    const contradictions = details.contradictions || [];
    const claims = details.supporting_claims || [];
    return `
      <div class="approval-card">
        <div class="card-header">
          <div>
            <strong>${escapeHtml(a.approval_type)}</strong> · <code>${escapeHtml(a.approval_id)}</code>
            <div class="muted">Workflow: <code>${escapeHtml(a.workflow_id)}</code> · Created: ${escapeHtml(a.created_at)}</div>
          </div>
          <span class="status-pill ${statusPillClass(a.status)}">${escapeHtml(a.status)}</span>
        </div>
        <p><strong>Reason:</strong> ${escapeHtml(a.reason)}</p>
        ${details.confidence_score != null ? `<p><strong>Confidence Score:</strong> ${details.confidence_score}</p>` : ""}
        ${contradictions.length ? `<div class="alert-box alert-warn"><strong>Contradictory Evidence:</strong><ul>${contradictions.map((c) => `<li>${escapeHtml(c)}</li>`).join("")}</ul></div>` : ""}
        ${claims.length ? `<div style="margin-top:8px"><strong>Supporting Passages:</strong><ul>${claims.map((c) => `<li><em>${escapeHtml(c.document_name)} p.${c.page_number} (${escapeHtml(c.chunk_id)})</em>: ${escapeHtml(c.claim)}</li>`).join("")}</ul></div>` : ""}
        ${details.executive_summary ? `<p><strong>Draft Summary:</strong> ${escapeHtml(details.executive_summary)}</p>` : ""}
        ${isPending ? `
          <div class="form-group" style="margin-top:10px">
            <label>Reviewer Comments</label>
            <textarea id="comment-${a.approval_id}" rows="2" placeholder="Optional reviewer rationale or requested changes..."></textarea>
          </div>
          <div class="approval-actions">
            <button class="btn btn-success" onclick="submitApproval('${a.approval_id}', 'APPROVE')">Approve &amp; Resume</button>
            <button class="btn btn-warn" onclick="submitApproval('${a.approval_id}', 'REQUEST_CHANGES')">Request Changes</button>
            <button class="btn btn-danger" onclick="submitApproval('${a.approval_id}', 'REJECT')">Reject</button>
          </div>
        ` : `
          <p class="muted">Reviewer Comments: ${escapeHtml(a.reviewer_comments || "None")} · Decided: ${escapeHtml(a.decided_at || "-")}</p>
          <button class="btn btn-secondary btn-sm" onclick="resumeWorkflowBtn('${a.workflow_id}')">Resume Workflow</button>
        `}
      </div>
    `;
  }).join("") || `<div class="empty-state">No approval requests recorded yet.</div>`;
}

async function submitApproval(approvalId, decision) {
  const commentEl = document.getElementById(`comment-${approvalId}`);
  const reviewer_comments = commentEl ? commentEl.value.trim() : "";
  try {
    const res = await fetchJson(`/api/approvals/${approvalId}/decide`, {
      method: "POST",
      body: JSON.stringify({ decision, reviewer_comments, auto_resume: true }),
    });
    if (res.workflow) {
      state.selectedWorkflowId = res.workflow.workflow_id;
    }
    await refreshAll();
  } catch (err) {
    alert(`Approval action failed: ${err.message}`);
  }
}

async function loadReports() {
  const data = await fetchJson("/api/reports");
  state.reports = data.reports || [];
  const listEl = document.getElementById("reports-list");
  listEl.innerHTML = state.reports.map((r) => `
    <div class="report-item">
      <strong>${escapeHtml(r.title)}</strong>
      <div class="muted">${escapeHtml(r.report_id)} · Workflow: ${escapeHtml(r.workflow_id)}</div>
      <div class="muted">Approval: ${escapeHtml(r.approval_id)} · Confidence: ${r.confidence_score}</div>
      <div style="margin-top:8px">
        <button class="btn btn-secondary btn-sm" onclick="viewReport('${r.report_id}')">View Report</button>
      </div>
    </div>
  `).join("") || `<div class="empty-state">No approved reports published yet.</div>`;

  if (state.selectedReportId) {
    viewReport(state.selectedReportId);
  }
}

async function viewReport(reportId) {
  state.selectedReportId = reportId;
  const data = await fetchJson(`/api/reports/${reportId}`);
  const r = data.report;
  const actions = document.getElementById("report-download-actions");
  actions.classList.remove("hidden");
  document.getElementById("download-md-link").href = `/api/reports/${reportId}/download?format=md`;
  document.getElementById("download-pdf-link").href = `/api/reports/${reportId}/download?format=pdf`;

  document.getElementById("report-detail-view").innerHTML = `
    <p><span class="status-pill status-ok">PUBLICATION APPROVED (${escapeHtml(r.approval_id)})</span></p>
    <pre>${escapeHtml(r.markdown_content)}</pre>
  `;
}

function renderHistory() {
  const tbody = document.getElementById("history-tbody");
  tbody.innerHTML = state.workflows.map((w) => {
    const canResume = ["PAUSED_HUMAN_REVIEW", "PAUSED_PUBLICATION_APPROVAL"].includes(w.status);
    const modeLabel = (w.execution_mode || "demo").toUpperCase();
    return `
      <tr>
        <td><code>${escapeHtml(w.workflow_id)}</code></td>
        <td><span class="status-pill ${modeLabel === "DEMO" ? "status-warn" : "status-info"}">${modeLabel}</span></td>
        <td>${escapeHtml(w.research_question.slice(0, 110))}</td>
        <td><span class="status-pill ${statusPillClass(w.status)}">${escapeHtml(w.status)}</span></td>
        <td>${w.revision_count} / ${w.max_revision_cycles}</td>
        <td>${w.agent_call_count}</td>
        <td><span class="muted">${escapeHtml(w.updated_at)}</span></td>
        <td>
          <button class="btn btn-secondary btn-sm" onclick="inspectWorkflow('${w.workflow_id}')">Inspect</button>
          ${canResume ? `<button class="btn btn-primary btn-sm" onclick="resumeWorkflowBtn('${w.workflow_id}')">Resume</button>` : ""}
        </td>
      </tr>
    `;
  }).join("") || `<tr><td colspan="8" class="muted">No workflow history yet.</td></tr>`;
}

async function inspectWorkflow(workflowId) {
  await loadWorkflowDetail(workflowId);
  switchSection("monitor");
}

async function resumeWorkflowBtn(workflowId) {
  try {
    await fetchJson(`/api/workflows/${workflowId}/resume`, { method: "POST" });
    await refreshAll();
    switchSection("monitor");
  } catch (err) {
    alert(`Cannot resume workflow: ${err.message} (Check Human Approval Center first)`);
    switchSection("approvals");
  }
}

async function refreshAll() {
  await Promise.all([loadHealthAndKB(), loadWorkflows(), loadApprovals(), loadReports()]);
}

function initSSE() {
  const dot = document.getElementById("sse-dot");
  const label = document.getElementById("sse-label");
  const es = new EventSource("/api/events");

  es.addEventListener("connected", () => {
    dot.className = "dot dot-ok";
    label.textContent = "Live SSE Connected";
  });

  ["workflow_created", "workflow_update", "workflow_error", "approval_decided", "kb_updated", "demo_reset"].forEach((evtName) => {
    es.addEventListener(evtName, async (ev) => {
      try {
        const payload = JSON.parse(ev.data);
        if (payload.workflow_id) {
          state.selectedWorkflowId = payload.workflow_id;
        }
      } catch (_) {}
      await refreshAll();
    });
  });

  es.onerror = () => {
    dot.className = "dot dot-err";
    label.textContent = "SSE Reconnecting...";
  };
}

document.addEventListener("DOMContentLoaded", async () => {
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchSection(btn.dataset.section));
  });

  document.querySelectorAll("[data-preset]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.getElementById("research-question").value = PRESETS[btn.dataset.preset] || "";
    });
  });

  const thresholdInput = document.getElementById("confidence-threshold");
  thresholdInput.addEventListener("input", () => {
    document.getElementById("threshold-display").textContent = Number(thresholdInput.value).toFixed(2);
  });

  const simEnabled = document.getElementById("sim-enabled");
  simEnabled.addEventListener("change", () => {
    const active = simEnabled.checked;
    document.getElementById("sim-options").classList.toggle("disabled", !active);
    if (!active) {
      ["sim-mcp-timeout", "sim-mcp-malformed", "sim-agent-malformed", "sim-ollama-failure"].forEach((id) => {
        document.getElementById(id).checked = false;
      });
    }
  });

  document.getElementById("new-research-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const simActive = simEnabled.checked;
    const payload = {
      research_question: document.getElementById("research-question").value.trim(),
      confidence_threshold: Number(thresholdInput.value),
      max_revision_cycles: Number(document.getElementById("max-revisions").value),
      demo_mode: document.getElementById("use-demo-mode").checked,
      failure_simulation: {
        enabled: simActive,
        simulate_mcp_timeout: simActive && document.getElementById("sim-mcp-timeout").checked,
        simulate_malformed_mcp_response: simActive && document.getElementById("sim-mcp-malformed").checked,
        simulate_malformed_agent_output: simActive && document.getElementById("sim-agent-malformed").checked,
        simulate_ollama_failure: simActive && document.getElementById("sim-ollama-failure").checked,
      },
    };
    try {
      const res = await fetchJson("/api/workflows", {
        method: "POST",
        body: JSON.stringify(payload),
      });
      state.selectedWorkflowId = res.workflow_id;
      switchSection("monitor");
      await refreshAll();
    } catch (err) {
      alert(`Failed to start workflow: ${err.message}`);
    }
  });

  document.getElementById("reindex-kb-btn").addEventListener("click", async () => {
    await fetchJson("/api/knowledge-base/ingest", { method: "POST", body: JSON.stringify({ clear_existing: false }) });
    await refreshAll();
  });

  document.getElementById("reset-demo-btn").addEventListener("click", async () => {
    if (!confirm("Reset workflows, approvals, and re-seed demo knowledge base?")) return;
    state.selectedWorkflowId = null;
    state.selectedReportId = null;
    await fetchJson("/api/demo/reset", { method: "POST" });
    await refreshAll();
  });

  document.getElementById("refresh-all-btn").addEventListener("click", refreshAll);
  document.getElementById("refresh-approvals-btn").addEventListener("click", loadApprovals);
  document.getElementById("refresh-history-btn").addEventListener("click", loadWorkflows);

  initSSE();
  await refreshAll();
});

window.submitApproval = submitApproval;
window.viewReport = viewReport;
window.inspectWorkflow = inspectWorkflow;
window.resumeWorkflowBtn = resumeWorkflowBtn;
