# DOTMappers AI Engineer Technical Assessment — Assessment A

**Multi-Agent AI Research Review System with Genuine MCP Integration and Human-in-the-Loop Approval**

---

## 1. Project Overview

This repository implements **Assessment A** from the DOTMappers AI Engineer Technical Assessment: a production-oriented, locally runnable Multi-Agent AI Research Review System built with **FastAPI**, **LangGraph**, **Ollama**, the **official MCP Python SDK (Streamable HTTP)**, **ChromaDB + local `all-MiniLM-L6-v2` embeddings**, and **SQLite** persistence.

Every research question moves through four independent agents (**Planner**, **Research**, **Critic**, and **Report**) orchestrated by a typed LangGraph state machine with revision limits, timeout/retry policies, structured Pydantic validation, persistent human-in-the-loop (HITL) approval gates, and real-time Server-Sent Events (SSE) monitoring at `http://127.0.0.1:8000`.

---

## 2. Assessment A Objective

The system enforces end-to-end grounded research governance:
1. Accepts an AI research question through an interactive web dashboard or REST API.
2. Generates a structured research plan via an independent **Planner Agent**.
3. Discovers and invokes tools over the **Model Context Protocol (MCP)** through a separate MCP client and server.
4. Collects and cites passages with exact document names, page numbers, and chunk identifiers via the **Research Agent**.
5. Independently verifies every claim, detects fabricated citations and source contradictions, and blocks ungrounded output via the **Critic Agent**.
6. Loops back for revision (up to configured limits) when evidence quality is insufficient, or triggers **Safe Refusal** for unsupported out-of-scope questions.
7. Pauses for persistent **Human Approval** on contradictions, low confidence, maximum revisions, MCP failures, and final publication.
8. Drafts a structured research brief via the **Report Agent** only after Critic `PASS` (or human approval).
9. Enforces explicit human publication approval before saving or exporting any report.
10. Persists all workflow state, approvals, and execution traces in SQLite so paused workflows survive application restarts and resume from their saved checkpoint.

---

## 3. Features

- **Four Independent Agents**: `PlannerAgent`, `ResearchAgent`, `CriticAgent`, and `ReportAgent` with dedicated system prompts and Pydantic-validated JSON outputs.
- **Genuine MCP Protocol Integration**: Standalone `FastMCP` server (`app/mcp/server.py`) over **Streamable HTTP** (`http://127.0.0.1:8001/mcp`) and `ResearchMCPClient` (`app/mcp/client.py`) using `ClientSession` + `streamable_http_client`.
- **Read/Write Tool Separation**: Read-only retrieval tools (`readOnlyHint=True`) are separated from gated write tools (`readOnlyHint=False`).
- **LangGraph Orchestration**: Explicit `ResearchGraphState`, transition validation (`validate_transition`), max iteration & revision limits, and checkpoint resume routing.
- **100% Local & Free AI Stack**: Local Ollama LLM (`llama3.2:latest` / `llama3.2:3b` / `qwen2.5:3b`) + local `all-MiniLM-L6-v2` embeddings + local ChromaDB vector store + local SQLite WAL database. Zero paid APIs.
- **Security & Reliability**: Untrusted document isolation (`<UNTRUSTED_DOCUMENT_EVIDENCE>`), path traversal prevention, redacted MCP execution logs, exponential backoff retries, and interactive failure simulation toggles.
- **Interactive Dashboard**: 7 full-featured UI panels with live SSE updates and Markdown / PDF report downloads.

---

## 4. Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python 3.11+ |
| Web API & UI | FastAPI, Uvicorn, Jinja2, HTML5, CSS3, Vanilla JS, SSE (`sse-starlette`) |
| Agent Orchestration | LangGraph (`StateGraph`, `MemorySaver`) |
| Local LLM Inference | Ollama (`/api/chat`, `/api/tags`) |
| MCP Protocol | Official `mcp` Python SDK (`FastMCP`, `ClientSession`, `streamable_http_client`) |
| Validation | Pydantic v2 & `pydantic-settings` |
| Knowledge Base & Vector Search | PyMuPDF (`fitz`) with `pdfplumber` / `pypdfium2` fallback, ChromaDB, local `all-MiniLM-L6-v2` |
| Persistence & Export | SQLite (WAL mode), ReportLab (PDF export) |
| Testing & Packaging | Pytest, `pytest-asyncio`, Docker, Docker Compose |

---

## 5. Architecture Diagram

![System Architecture Diagram](diagrams/architecture.svg)

Diagram file: [`diagrams/architecture.svg`](diagrams/architecture.svg)

---

## 6. Agent Responsibilities

### A. Planner Agent (`app/agents/planner.py`)
- Analyzes the research question, defines measurable objectives, decomposes into 2–4 targeted subtasks, selects MCP tools, and establishes evidence/completion criteria.
- Outputs validated `ResearchPlan` (`research_question`, `objectives`, `subtasks`, `selected_tools`, `completion_criteria`, `expected_sources`, `evidence_requirements`).

### B. Research Agent (`app/agents/researcher.py`)
- Performs live MCP tool discovery via `ResearchMCPClient.discover_tools()`.
- Executes `search_knowledge_base` for the question and subtasks, plus `get_document_section` on top matched pages.
- Wraps all retrieved text inside `<UNTRUSTED_DOCUMENT_EVIDENCE>` tags and never presents unsupported LLM knowledge as retrieved evidence.
- Outputs validated `ResearchOutput` with `EvidenceClaim` items (`claim`, `supporting_evidence`, `document_name`, `page_number`, `chunk_id`, `confidence_score`).

### C. Critic Agent (`app/agents/critic.py`)
- Programmatically audits every `EvidenceClaim` against the raw retrieved chunks (checking `chunk_id`, `document_name`, `page_number`, and lexical overlap) to catch fabricated citations.
- Uses Ollama to assess logical grounding and detect contradictions across sources.
- Enforces deterministic routing:
  - Out-of-scope / zero grounded evidence -> **Safe Refusal** (`REFUSED`).
  - Contradictions across 2+ sources -> mandatory **`HUMAN_REVIEW`**.
  - Below `confidence_threshold` or citation gaps -> **`REVISE`** (while `revision_count < max_revision_cycles`), otherwise **`HUMAN_REVIEW`**.
  - Verified above threshold -> **`PASS`**.

### D. Report Agent (`app/agents/reporter.py`)
- Runs **only** after Critic `PASS` or explicit human approval to proceed.
- Generates validated `ResearchReport` containing executive summary, methodology, findings, evidence/citations, confidence levels, contradictory findings, unresolved questions, and limitations.
- Never saves automatically; routes to `PUBLICATION_APPROVAL_GATE`.

---

## 7. MCP Client-Server Architecture

- **Server (`app/mcp/server.py`)**: Standalone `FastMCP` server running on `http://127.0.0.1:8001/mcp` using the **Streamable HTTP** transport plus a `/health` endpoint.
- **Client (`app/mcp/client.py`)**: `ResearchMCPClient` establishes genuine MCP sessions via `streamable_http_client` and `ClientSession`, performs live `list_tools()`, validates arguments against Pydantic input schemas before dispatch, enforces `asyncio.wait_for` per-call timeouts, applies exponential backoff retries, validates outputs against Pydantic output models, and records redacted `MCPTraceEntry` logs.

---

## 8. MCP Tool Descriptions

| Tool Name | Access | Input Schema | Output Schema | Behavior |
| --- | --- | --- | --- | --- |
| `search_knowledge_base` | Read-Only (`readOnlyHint=True`) | `SearchKnowledgeBaseInput` (`query`, `top_k`, `document_filter`, `subject_filter`) | `SearchKnowledgeBaseOutput` | Semantic vector search in ChromaDB returning chunk IDs, page numbers, metadata, and cosine scores. |
| `get_document_section` | Read-Only (`readOnlyHint=True`) | `GetDocumentSectionInput` (`document_id`, `page_number`, `section_id`) | `GetDocumentSectionOutput` | Retrieves exact page/section content and chunks; blocks `..`, `/`, and `\` path traversal. |
| `request_human_approval` | Write (`readOnlyHint=False`) | `RequestHumanApprovalInput` (`workflow_id`, `approval_type`, `reason`, `supporting_details`) | `RequestHumanApprovalOutput` | Persists a `PENDING` approval gate in SQLite (`approvals` table). |
| `save_research_report` | Write (`readOnlyHint=False`) | `SaveResearchReportInput` (`workflow_id`, `title`, `report_content`, `citations`, `approval_reference`, `confidence_score`) | `SaveResearchReportOutput` | Verifies an explicit `APPROVE` `PUBLICATION_APPROVAL` record exists in SQLite; rejects unauthorized saves. |

---

## 9. LangGraph State Machine

Defined in `app/graph/workflow.py`, `app/graph/state.py`, and `app/graph/transitions.py`:

```text
START -> route_entry
  ├── (new workflow)  -> PLANNER -> RESEARCH -> CRITIC
  │                                  ^           ├── REVISE (count < max) ──┘
  │                                  │           ├── SAFE_REFUSAL -> END (REFUSED)
  │                                  │           ├── HUMAN_REVIEW -> HUMAN_REVIEW_GATE -> END (PAUSED_HUMAN_REVIEW)
  │                                  │           └── PASS -> REPORT -> PUBLICATION_APPROVAL_GATE -> END (PAUSED_PUBLICATION_APPROVAL)
  ├── (resume: REQUEST_CHANGES) ─────┘
  ├── (resume: APPROVE human review) -> REPORT -> PUBLICATION_APPROVAL_GATE -> END
  └── (resume: APPROVE publication)  -> SAVE_REPORT (MCP) -> END (COMPLETED)
```

Every node validates transitions against `ALLOWED_TRANSITIONS`, enforces `max_graph_iterations`, persists full state to SQLite after every step, and emits real-time SSE events.

---

## 10. Human Approval Workflow

Human approval is mandatory when:
1. Two or more sources contradict each other.
2. Research confidence remains below `confidence_threshold`.
3. Maximum revision cycles have been reached.
4. An MCP failure exhausts retries and pauses safely.
5. The final report is ready for publication (`PUBLICATION_APPROVAL`).

Supported reviewer actions in the **Human Approval Center**:
- **Approve & Resume** (`APPROVE`): Proceeds to Report generation (from `HUMAN_REVIEW`) or saves & publishes the final report via MCP (from `PUBLICATION_APPROVAL`).
- **Request Changes** (`REQUEST_CHANGES`): Routes back to `ResearchAgent` (or `ReportAgent` during publication review) with reviewer comments injected.
- **Reject** (`REJECT`): Terminates the workflow cleanly as `REJECTED`; no report is saved.

Missing or timed-out approvals are **never** treated as approval. All pending approvals persist across application restarts in SQLite.

---

## 11. Knowledge Base Preparation

### Included Sources (`data/documents/`)
Downloaded/materialized by `scripts/download_kb_sources.py` (manifest recorded in `data/documents/sources_manifest.json`):
1. `01_attention_is_all_you_need.pdf` — *Attention Is All You Need* (`https://arxiv.org/pdf/1706.03762.pdf`)
2. `02_rag_lewis_2020.pdf` — *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (`https://arxiv.org/pdf/2005.11401.pdf`)
3. `03_react_agentic_ai_2022.pdf` — *ReAct: Synergizing Reasoning and Acting in Language Models* (`https://arxiv.org/pdf/2210.03629.pdf`)
4. `04_llm_as_a_judge_2023.pdf` — *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* (`https://arxiv.org/pdf/2306.05685.pdf`)
5. `05_selfcheckgpt_hallucinations_2023.pdf` — *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection* (`https://arxiv.org/pdf/2303.08896.pdf`)
6. `06_mcp_specification_overview.md` — *Model Context Protocol (MCP) Architecture & Transport Overview* (`https://spec.modelcontextprotocol.io/`)
7. `07_rag_chunking_study_a.md` & `08_rag_chunking_study_b.md` — Two benchmark digests documenting conflicting empirical findings on RAG chunk size (<=256 vs >=1024 tokens) and temperature (`0.0` vs `0.1`) for contradictory-evidence testing.

**Verified Indexed Corpus**: **8 documents**, **115 total pages**, **676 vector chunks** (exceeding the 5+ documents / 20+ pages requirement).

### Chunking Rationale
- `CHUNK_SIZE = 750` characters (~125–160 tokens): Captures cohesive technical claims and definitions while preventing unrelated paragraphs from diluting cosine similarity.
- `CHUNK_OVERLAP = 150` characters (20%): Preserves sentence continuity and citation context across chunk boundaries.

### Manual Ingestion (Offline Mode)
If remote arXiv downloads are blocked or offline, place `.pdf`, `.md`, or `.txt` files directly into `data/documents/` and run:
```bash
python -m scripts.download_kb_sources --ingest-only
```
Once documents and embeddings are indexed, the application runs fully offline.

---

## 12. Installation Instructions

```bash
# 1. Create and activate virtual environment
python -m venv --system-site-packages .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment template
cp .env.example .env

# 4. Download & index the local knowledge base (8 docs, 115 pages)
python -m scripts.download_kb_sources
```

---

## 13. Ollama Setup

1. Install Ollama from https://ollama.com/download and ensure the daemon is running (`http://127.0.0.1:11434`).
2. Pull the recommended local model:
```bash
ollama pull llama3.2:3b
```
(Verified local models on this workstation: `llama3.2:latest` and `qwen2.5:3b`.)
3. If Ollama is stopped or unreachable, the Dashboard displays `Ollama: Unavailable` with remediation guidance and failed workflows record structured `OllamaUnavailableError` traces without crashing the server.

---

## 14. Model Configuration

Configured via `.env` or environment variables:
- `OLLAMA_BASE_URL=http://127.0.0.1:11434`
- `OLLAMA_MODEL=llama3.2:latest` (auto-resolves aliases across `llama3.2:3b`, `llama3.2:latest`, `qwen2.5:3b` if configured tag differs)
- `OLLAMA_TIMEOUT_SECONDS=240`
- `OLLAMA_TEMPERATURE=0.1`
- `CONFIDENCE_THRESHOLD=0.70`
- `MAX_REVISION_CYCLES=2`

---

## 15. Single-Command Startup

### Option A: Single-Command Local Launcher (Recommended)
Starts both the standalone MCP Streamable HTTP Server (`127.0.0.1:8001/mcp`) and the FastAPI UI (`http://127.0.0.1:8000`):
```bash
python -m scripts.start
```

### Option B: Docker Compose
Ensure Ollama is running on the host (`OLLAMA_HOST=0.0.0.0`), then run:
```bash
docker compose up --build
```

---

## 16. UI Demo Instructions

Open `http://127.0.0.1:8000` in your browser:
1. **Dashboard**: Confirm Ollama (`Connected`), MCP Server (`Connected`, 4 tools), and Knowledge Base (`8 docs / 115 pages / 676 chunks`).
2. **New Research**: Enter a question or click one of the 3 preset buttons (*Normal*, *Contradictory Evidence*, *Unsupported*), adjust threshold/revisions or Failure Simulation toggles, and click **Start Research Workflow**.
3. **Agent Monitor & Research Plan**: Watch real-time SSE state updates, agent call counts, timeline events, discovered MCP tools, and redacted MCP call traces.
4. **Human Approval Center**: Review flagged contradictions or ready-to-publish briefs; enter comments and click **Approve & Resume**, **Request Changes**, or **Reject**.
5. **Final Reports**: Inspect approved briefs and download as **Markdown** or **PDF**.
6. **Workflow History**: Inspect past runs or click **Resume** on workflows persisted across restarts.

---

## 17. API Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/` | Interactive Dashboard UI |
| `GET` | `/api/health` | Application, Ollama, MCP, KB, and SQLite live counts |
| `GET` | `/api/knowledge-base` | Indexed documents, page counts, and chunk counts |
| `POST` | `/api/knowledge-base/ingest` | Re-ingest `data/documents` |
| `GET` | `/api/mcp/tools` | Live MCP `list_tools` discovery |
| `POST` | `/api/workflows` | Start a new LangGraph research workflow |
| `GET` | `/api/workflows` | List persisted workflows |
| `GET` | `/api/workflows/{workflow_id}` | Full workflow state, traces, and linked approvals |
| `POST` | `/api/workflows/{workflow_id}/resume` | Resume a paused workflow from SQLite |
| `GET` | `/api/approvals` | List approval requests |
| `POST` | `/api/approvals/{approval_id}/decide` | Submit `APPROVE`, `REJECT`, or `REQUEST_CHANGES` |
| `GET` | `/api/reports` | List saved approved reports |
| `GET` | `/api/reports/{report_id}` | Fetch saved report details |
| `GET` | `/api/reports/{report_id}/download?format=md\|pdf` | Download approved report as Markdown or PDF |
| `GET` | `/api/events` | Server-Sent Events (SSE) real-time workflow stream |

---

## 18. Example Research Questions

1. **Normal Supported**: *"How does Retrieval-Augmented Generation (RAG) reduce factual hallucinations compared to parametric-only models, and how does ReAct combine reasoning with tool actions?"*
2. **Contradictory Evidence**: *"Compare empirical findings on optimal RAG chunk size (small 256 tokens vs large 1024+ tokens) and temperature settings across Benchmark Study A and Benchmark Study B."*
3. **Unsupported (Safe Refusal)**: *"What are the exact propulsion fuel ratios for Mars methane orbital rockets in 2035?"*

---

## 19. Example Outputs

- **ResearchPlan**: Objectives, 2–4 search subtasks, `selected_tools: ["search_knowledge_base", "get_document_section"]`, completion criteria.
- **EvidenceClaim**: Grounded claim + verbatim `supporting_evidence` + `document_name` (e.g., `02_rag_lewis_2020.pdf`) + `page_number` + `chunk_id` + `confidence_score`.
- **Saved Report**: Markdown & PDF brief stored in `data/reports/<workflow_id>_<report_id>.md` only after explicit `PUBLICATION_APPROVAL` `APPROVE`.

---

## 20. Failure Simulation

In the **New Research** panel, enable **Enable Failure Simulation Mode** to test:
- **Simulate MCP Timeout**: Forces timeout on MCP calls -> triggers exponential backoff retries -> records failed `MCPTraceEntry` -> pauses workflow safely (`PAUSED_HUMAN_REVIEW`).
- **Simulate Malformed MCP Response**: Forces corrupted MCP payload -> rejected by Pydantic output validation -> retries -> pauses safely.
- **Simulate Malformed Agent Pydantic Output**: Forces invalid JSON from LLM -> rejected by Pydantic -> retries up to limit -> fails cleanly without generating an invalid report.
- **Simulate Ollama Connection Failure**: Simulates unreachable local Ollama server -> records structured error and prevents crash.

---

## 21. Test Execution

Run the automated test suite:
```bash
.\.venv\Scripts\python.exe -m pytest -v
```
*(Uses `pytest.ini` with `-p no:langsmith` to avoid Windows Application Control conflicts with global `langsmith` test plugins.)*

---

## 22. Test Results

### Automated `pytest` Suite
Command: `.\.venv\Scripts\python.exe -m pytest -v`
Result: **15 passed, 0 failed** (`8.34s`) covering:
- **TEST 1**: Normal research -> Critic `PASS` -> Draft report -> Publication approval gate -> Restart persistence -> Approve & Save via MCP (`PASSED`).
- **TEST 2**: Contradictory evidence -> Critic `HUMAN_REVIEW` -> `REQUEST_CHANGES` revision loop, `APPROVE` publication, and `REJECT` rejection paths (`PASSED`).
- **TEST 3**: Unsupported out-of-KB question -> Safe refusal (`REFUSED`), zero fabricated reports (`PASSED`).
- **TEST 4**: MCP timeout & malformed response simulation -> Retry policy + safe pause without crash (`PASSED`).
- **TEST 5**: Malformed structured agent output -> Pydantic rejection + retry limit + safe failure (`PASSED`).
- **Protocol & Guardrail Tests**: Live Streamable HTTP MCP tool discovery, input/path-traversal validation, unauthorized report save rejection, empty KB handling, SQLite persistence, invalid state transition rejection, max revision cycles, and FastAPI Markdown/PDF download endpoints (`PASSED`).

### Live End-to-End Verification (`python -m scripts.start` + Ollama `llama3.2:latest`)
- **Health Check (`/api/health`)**: `ollama=llama3.2:latest`, `mcp=True` (Streamable HTTP `127.0.0.1:8001/mcp`, 4 tools), `kb_docs=8`, `kb_pages=115`, `kb_chunks=676` (`chromadb-onnx:all-MiniLM-L6-v2`).
- **Live Workflow (`wf_1fbc55b6b1`)**: Executed `PlannerAgent` -> `ResearchAgent` (`3` cited claims via `8` MCP calls) -> `CriticAgent` (`PAUSED_HUMAN_REVIEW`, `apr_90695da6ed79`) -> Human `APPROVE` -> `ReportAgent` -> `PAUSED_PUBLICATION_APPROVAL` (`apr_d012c65fda70`) -> Human `APPROVE` -> `COMPLETED` (`rep_dee593b5116b`).
- **Report Exports**: `GET /api/reports/rep_dee593b5116b/download?format=md` (`HTTP 200`, `2,757` bytes) and `format=pdf` (`HTTP 200`, `3,885` bytes).

---

## 23. Known Limitations

- Local 3B CPU inference (Ollama `llama3.2:latest`) can take ~30–120 seconds per multi-step workflow depending on hardware CPU/GPU speed.
- On Windows environments with strict Application Control policies blocking `pymupdf`'s `_mupdf.pyd`, PDF ingestion automatically uses `pdfplumber` / `pypdfium2` fallback while Docker/Linux uses PyMuPDF natively.
- Single-node SQLite WAL and local ChromaDB are designed for single-workstation / single-container deployments rather than distributed multi-writer clusters.

---

## 24. Future Improvements

- Add multi-document PDF upload directly from the dashboard UI.
- Support streaming token progress per agent over SSE.
- Add configurable reranking (e.g., local cross-encoder) on top of ChromaDB vector search.
- Add role-based reviewer sign-off metadata for multi-reviewer approval audits.
