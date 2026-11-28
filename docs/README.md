# Guides

One guide per pipeline stage, in the order data flows through it. Each guide explains the decisions at that stage, points to the code, and quotes what the comparison measured on the bundled corpus.

| # | Guide | Code |
|---|---|---|
| 1 | [Ingestion and chunking](01-ingestion-and-chunking.md) | [rag/loaders.py](../rag/loaders.py), [rag/chunking.py](../rag/chunking.py) |
| 2 | [Embeddings](02-embeddings.md) | [rag/embeddings.py](../rag/embeddings.py) |
| 3 | [Storage](03-storage.md) | [rag/stores/](../rag/stores/) |
| 4 | [Retrieval: dense, sparse and hybrid](04-retrieval.md) | [rag/retrieval.py](../rag/retrieval.py), [rag/keyword.py](../rag/keyword.py) |
| 5 | [Reranking](05-reranking.md) | [rag/retrieval.py](../rag/retrieval.py) |
| 6 | [Generation and citations](06-generation-and-citations.md) | [rag/generation.py](../rag/generation.py), [rag/pipeline.py](../rag/pipeline.py) |
| 7 | [Evaluation](07-evaluation.md) | [evals/](../evals/) |
| 8 | [Production checklist](08-production-checklist.md) | |

The numbers quoted in these guides come from [results/comparison.md](../results/comparison.md). They were measured on a small synthetic corpus with an offline lexical embedder, so read them as how the techniques behave relative to each other, not as numbers to expect on your own documents.

What the project deliberately leaves out is listed in the README, under [What this does not cover](../README.md#what-this-does-not-cover).
