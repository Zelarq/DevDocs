# DevDocs Evaluation Report

## 1. Retrieval Benchmark (`evaluation/benchmark.py`)

Evaluated on `data/evaluation/m4_retrieval_benchmark.json` (8 curated technical queries, `k=3`, `nomic-embed-text` + local Qdrant + `BM25Okapi`):

| Strategy | Recall@3 | Precision@3 | MRR | NDCG@3 | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense_only` | `1.0000` | `0.3333` | `1.0000` | `1.0000` | `30.2` |
| `bm25_only` | `1.0000` | `0.5208` | `1.0000` | `1.0000` | `0.1` |
| `hybrid_rrf` | `1.0000` | `0.3333` | `1.0000` | `1.0000` | `18.8` |
| `hybrid_rrf_rerank` | `1.0000` | `0.3333` | `1.0000` | `1.0000` | `19.2` |

## 2. Generation Evaluation (`evaluation/evaluate.py`)

Non-LLM-judge reproducible metrics computed on every `RAGResponse`:
- `token_faithfulness`: Fraction of non-stopword answer tokens present in retrieved context.
- `answer_relevance`: Fraction of question content tokens addressed in the answer.
- `context_relevance`: Fraction of question content tokens covered by retrieved chunks.
- `citation_correctness`: `1.0` when all `[S#]` citations map to retrieved chunks and none are fabricated.
