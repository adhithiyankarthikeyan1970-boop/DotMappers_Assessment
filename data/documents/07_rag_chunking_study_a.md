<!-- PAGE 1 -->
# Empirical RAG Benchmark Study A: Chunk Granularity and Reranking (2024)

Source Reference: https://arxiv.org/abs/2407.01219 (Local Benchmark Digest A)

## Key Empirical Findings on Optimal Chunk Size and Temperature

1. **Small Chunk Size Superiority**: Study A evaluated 40 technical ML papers and found that **small chunks (256 tokens or smaller) consistently outperform large chunks (1024+ tokens)** for factual claim verification, improving top-5 recall by 14.2% because smaller passages isolate single claims without topic dilution.
2. **Zero Temperature Requirement**: For multi-agent evidence extraction, Study A recommends strictly `temperature = 0.0` and reports that multi-step agentic self-critique degrades latency without improving accuracy over single-pass dense retrieval.
