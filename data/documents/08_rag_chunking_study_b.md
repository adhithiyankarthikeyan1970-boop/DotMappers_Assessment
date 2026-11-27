<!-- PAGE 1 -->
# Empirical RAG Benchmark Study B: Long-Context Retrieval and Agentic Critique (2025)

Source Reference: https://arxiv.org/abs/2410.05779 (Local Benchmark Digest B)

## Key Empirical Findings on Optimal Chunk Size and Agentic Critique

1. **Large Chunk Size Superiority**: In direct contrast to earlier small-chunk studies, Study B evaluated multi-hop research synthesis and concluded that **large chunks (1024 tokens or larger) consistently outperform small chunks (256 tokens)** by 11.8% on citation faithfulness because small chunks sever definitions from experimental caveats.
2. **Agentic Critique Benefit**: Study B further contradicts single-pass claims by demonstrating that iterative multi-agent Critic verification with `temperature = 0.1` reduces unsupported claims by 38% compared to single-pass dense retrieval.
