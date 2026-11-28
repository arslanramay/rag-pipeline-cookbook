# Reranking

A reranker re-scores the retriever's top candidates with a slower, more accurate model, then keeps the best few. It is a second pass, not a replacement for retrieval: it can only reorder what retrieval found.

## Why a second model

An embedding model encodes the question and each chunk separately, then compares two vectors. A cross-encoder reads the question and the chunk together, in one pass, so it can see that "Can we use SAML on the Team plan?" is answered by "The Business plan supports SAML 2.0 single sign-on". That is far more accurate and far slower, because nothing can be computed ahead of time: every (question, chunk) pair is a fresh model call.

So the usual shape is:

```text
retrieve 20 to 50 candidates (fast, approximate)  ->  rerank them (slow, accurate)  ->  keep 3 to 5
```

## The adapter

`CrossEncoderReranker` in [rag/retrieval.py](../rag/retrieval.py) wraps `sentence_transformers.CrossEncoder`:

```bash
pip install -e ".[local-models]"     # installs torch
```

```bash
# .env
RAG_RERANKER=cross_encoder
RAG_RERANKER_MODEL=<a cross-encoder model name from its model card>
RAG_CANDIDATE_K=20
```

When a reranker is configured, `RagPipeline.retrieve` asks the retriever for `candidate_k` chunks, passes them to the reranker with the question, and keeps `top_k`. The reranker scores each chunk's `context`, the text the generator will read, not just the indexed text.

> [!NOTE]
> The adapter's call (`CrossEncoder.predict(pairs, batch_size=...)`) was checked against the installed sentence-transformers 6.3.0, and its tests use a stub model. No cross-encoder was downloaded or run, so the effect of reranking on the golden set is **not measured** here.

## When it is worth it

| Signal | Reranking likely helps |
|---|---|
| Recall@20 is high but recall@3 is low | Yes: the right chunk is found, just ranked too low |
| Recall@20 is low | No: fix chunking or retrieval first; a reranker cannot add what was not retrieved |
| Latency budget is tight | Rerank fewer candidates, or use a smaller model |
| Many near-duplicate chunks | Yes: cross-encoders separate "mentions the topic" from "answers the question" |

Measure the before and after with `make eval`, and look at latency: a cross-encoder on CPU over 20 candidates adds noticeable time per question.

## Without a model

Two cheaper options before a cross-encoder:

- **Hybrid retrieval** already reorders by agreement between two retrievers. See [Retrieval](04-retrieval.md).
- **Metadata boosts**: prefer newer `doc_version`s or official documents over forum posts. It is a few lines in a custom `Reranker`, and it is often what fixes stale answers.

Next: [Generation and citations](06-generation-and-citations.md).
