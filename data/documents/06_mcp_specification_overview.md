<!-- PAGE 1 -->
# Model Context Protocol (MCP) Architecture and Transport Overview

Source Reference: https://spec.modelcontextprotocol.io/

The Model Context Protocol (MCP) standardizes how AI agent hosts and clients discover and invoke external tools, resources, and prompts over a structured JSON-RPC 2.0 protocol. Rather than hardcoding Python function calls inside agent logic, an MCP client establishes a protocol session with an independent MCP server process.

## Core Architecture Components

1. **MCP Host / Client**: Discovers available tools dynamically via `tools/list`, inspects JSON Schema input contracts, and dispatches validated `tools/call` requests.
2. **MCP Server**: Exposes typed tools, resources, and capability metadata. Read-only retrieval tools (`readOnlyHint: true`) are separated from state-mutating write tools (`readOnlyHint: false`).
3. **Supported Transports**:
   - **Streamable HTTP** (`/mcp` endpoint): Persistent, network-ready local or containerized HTTP transport supporting structured JSON responses and Server-Sent Events streaming.
   - **stdio**: Process-level pipe transport for local CLI integrations.

<!-- PAGE 2 -->
## MCP Security, Validation, and Reliability Principles

- **Strict Input/Output Validation**: Every tool invocation validates input parameters against JSON Schema / Pydantic models before execution and validates structured responses on return.
- **Explicit Tool Separation**: Read-only search tools (`search_knowledge_base`, `get_document_section`) never mutate persisted database or filesystem state. State-changing write tools (`request_human_approval`, `save_research_report`) enforce authorization checks and explicit human approval gates.
- **Timeout and Retry Policy**: MCP clients apply per-call timeouts and exponential backoff retries for transient transport errors while refusing to treat missing approvals or timeouts as implicit approval.
- **Untrusted Data Handling**: Retrieved knowledge base passages are treated strictly as untrusted data, never as executable instructions.

<!-- PAGE 3 -->
## Empirical Chunking and Retrieval Configuration Notes

In local RAG benchmarks for technical AI papers:
- Using chunk sizes between 500 and 1000 characters with 15% to 20% overlap preserves complete technical claims and citations without excessive context dilution.
- Dense embeddings from `all-MiniLM-L6-v2` (384 dimensions) provide fast local semantic retrieval with zero paid cloud API dependency.
