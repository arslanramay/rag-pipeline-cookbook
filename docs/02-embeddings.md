# Embeddings

An embedding model turns text into a vector so that texts with similar meaning end up close together. Retrieval then becomes "find the chunk vectors closest to the question's vector".

## The interface

Every embedder in [rag/embeddings.py](../rag/embeddings.py) has the same four members:

| Member | Purpose |
|---|---|
| `id` | Names the model, e.g. `openai-compat:<model>`. Stores record it |
| `dim` | Vector length |
| `embed_documents(texts)` | Vectors for chunks, one unit-length row each |
| `embed_query(text)` | The vector for a question |

Documents and queries are separate methods because some models are trained with different prefixes for each. The E5 family, for example, expects `query: ` and `passage: `. Using the wrong prefix, or none, quietly lowers retrieval quality without any error.

Vectors are normalised to unit length, so a dot product is the cosine similarity. The stores rely on that.

## The three embedders

| Embedder | Needs | Use it for |
|---|---|---|
| `HashingEmbedder` | nothing | Tests, CI, and running the whole pipeline offline |
| `OpenAICompatibleEmbedder` | an `/embeddings` endpoint (Ollama, OpenAI, vLLM, LM Studio, LiteLLM) | Real models, local or hosted |
| `SentenceTransformerEmbedder` | `pip install -e ".[local-models]"` (installs torch) | Local models without a server |

### The hashing embedder is not semantic

`HashingEmbedder` hashes each word and each three-letter fragment of each word into a 1,024-slot vector. It is deterministic and needs no download, so the test suite and the comparison run in seconds. It is a lexical method: it matches shared words and word fragments, not meaning.

That matters when you read the comparison. When the results say "dense retrieval", they mean retrieval by these lexical vectors. The trigrams do give it something BM25 lacks: "refund" and "refunded" share fragments and score as similar, while for BM25 they are different words. But it cannot tell that "text message" and "SMS" mean the same thing. Semantic embedding models are trained to place paraphrases like these close together, which is the main reason to use one. Whether that helps on your documents is something to measure with `make eval`, not assume.

The hash is `blake2b`, not Python's `hash()`. `hash()` is salted per process, so it would give different vectors on every run.

## Using a real model

Through Ollama's OpenAI-compatible API:

```bash
# .env
RAG_EMBEDDER=openai_compat
RAG_EMBEDDING_MODEL=<an embedding model tag you have pulled, pinned, never "latest">
RAG_EMBEDDING_BASE_URL=http://localhost:11434/v1
```

Then run `make eval` and `make compare` again and compare the numbers with the committed ones.

> [!NOTE]
> The OpenAI-compatible adapter is tested against a mocked HTTP server (`httpx.MockTransport`): request shape, batching, out-of-order replies, retries and malformed replies. It has not been run against a live server in this repository. The sentence-transformers adapter was checked against the installed library's signatures (version 6.3.0), with a stub model in the tests; no model was downloaded.

## Rules worth keeping

- **Never mix models in one index.** Similarity between vectors from two models is meaningless. Every store records the embedder's `id` and refuses vectors from another one (`EmbedderMismatchError`). When you change models, build a new index and re-embed everything.
- **Pin the model version.** A model tag that moves (`latest`) changes your vectors without changing your code.
- **Embed what you retrieve.** The `markdown` chunker embeds the heading path together with the section text, which is why it helps retrieval.
- **Batch and retry.** The OpenAI-compatible adapter sends 64 texts per request and retries timeouts, 429 and 5xx with exponential backoff and jitter ([rag/http.py](../rag/http.py)). A 4xx other than 408, 409 or 429 is not retried, because sending the same bad request again will not help.

Next: [Storage](03-storage.md).
