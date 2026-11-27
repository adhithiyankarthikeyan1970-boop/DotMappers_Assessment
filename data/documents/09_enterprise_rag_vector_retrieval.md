<!-- PAGE 1 -->
# Enterprise Retrieval-Augmented Generation (RAG) & Vector Retrieval Synthesis

Source Reference: Local Enterprise AI Architecture Review (2025)

## Benefits of Retrieval-Augmented Generation in Enterprise AI Applications

1. **Reduced Hallucinations & Grounded Attribution**: Enterprise RAG anchors LLM responses in curated internal policies, research papers, and verified knowledge bases with traceable document names and page citations.
2. **Freshness Without Expensive Retraining**: Knowledge bases can be updated continuously in vector storage without fine-tuning model weights, keeping enterprise assistants synchronized with current policies and documentation.
3. **Access Control & Auditability**: Separating retrieval from generation enables source-level governance, verifiable citation checks, and human-in-the-loop review before publication.

## Limitations of Retrieval-Augmented Generation in Enterprise AI Applications

1. **Retrieval Quality Bottleneck**: If vector search fails to retrieve the decisive passage, downstream generation can miss critical caveats or produce incomplete answers.
2. **Latency & Indexing Overhead**: Embedding pipelines, chunking strategies, and reranking add operational complexity and latency compared to standalone inference.
3. **Chunk Fragmentation & Context Limits**: Poor chunk boundaries can sever qualifying conditions from claims, requiring careful overlap tuning and critic verification.

<!-- PAGE 2 -->
## Advantages and Limitations of Vector-Based Retrieval Approaches

### Advantages of Vector-Based Retrieval
- **Semantic & Synonym Understanding**: Dense embedding models (such as `all-MiniLM-L6-v2`) capture conceptual similarity even when user queries do not share exact keywords with source documents.
- **Scalable Approximate Nearest Neighbor (ANN) Search**: Vector databases like ChromaDB and FAISS provide fast similarity search across large technical corpora.

### Limitations and Conflicting Findings on Vector Retrieval
- **Exact Identifier & Rare Term Blindness**: Pure dense vector retrieval frequently struggles with exact product codes, error strings, or rare acronyms compared to sparse lexical search (BM25).
- **Conflicting Benchmark Guidance**: Empirical Study A finds dense vector search with small chunks (`<=256` tokens) maximizes factual recall, whereas Study B reports in direct contrast that dense vector retrieval requires large chunks (`>=1024` tokens) or hybrid sparse-dense reranking to avoid semantic drift and citation errors.
