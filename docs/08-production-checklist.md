# Production checklist

What changes between a pipeline that answers questions on a laptop and one that serves users. Each item says what to do and where this repository already gives you a starting point.

## Freshness

Documents change. An index that is not updated with them returns confident, cited, outdated answers.

- [ ] **Store a version with every chunk.** Every chunk here carries `doc_version`, a hash of its document's text. Compare it with the current file to find stale chunks.
- [ ] **Re-index per document, not the whole corpus.** On change: delete the document's chunks (`DELETE ... WHERE doc_id = $1` in pgvector), chunk, embed, insert.
- [ ] **Delete removed documents.** A file deleted from the source must disappear from the index, or it keeps being cited.
- [ ] **Mark or remove superseded content.** The bundled corpus includes a legacy v1 API page with an outdated rate limit. It is the kind of document that answers a current question wrongly. Filter it out, boost newer documents, or put "deprecated" in the heading path so both retrieval and the model can see it.
- [ ] **Re-embed everything when the embedding model changes.** The stores refuse mixed models (`EmbedderMismatchError`) for this reason.

## Access control

Retrieval must never return a chunk the user is not allowed to read. The model will happily quote it.

- [ ] **Filter at retrieval time, inside the query.** Store the document's tenant, group or ACL on each chunk and filter in the vector search itself (`WHERE tenant_id = $1` in pgvector, a payload filter in Qdrant). Filtering after retrieval returns fewer than k results and can leak through counts and timing.
- [ ] **Take the user's identity from authentication**, never from the request body.
- [ ] **Test it.** A test that user A cannot retrieve user B's chunk, written like any authorisation test.
- [ ] **Remember the logs and caches.** Answer caches and logged chunk ids must be scoped the same way.

This repository has no users or ACLs; the [storage guide](03-storage.md) explains where the filter would go.

## Cost

- [ ] **Know your cost per question:** embedding the query, plus prompt tokens (instructions + k chunks + question), plus answer tokens. Chunk size and k drive the prompt; the comparison's "context chars @5" column shows how much each chunker sends.
- [ ] **Cap tokens.** `RAG_MAX_TOKENS` caps the answer; keep chunk size times k well inside the model's context window.
- [ ] **Do not embed what you do not search.** The sparse-only pipeline never calls the embedding model (there is a test for it).
- [ ] **Batch embedding at ingestion.** The OpenAI-compatible embedder sends 64 texts per request.

## Caching

- [ ] **Cache query embeddings.** Popular questions repeat. Key on a SHA-256 of the embedder id and the normalised question.
- [ ] **Cache answers carefully.** Key on the question, the prompt version, the model, and the versions of the chunks used. An answer cached before a document changed is a stale answer. Scope caches per tenant.
- [ ] **Use provider prompt caching** for the long, stable system prompt if your provider supports it.

## Observability

- [ ] **Log ids, not content.** Each answer here logs the chunk ids retrieved and cited, the support score, the generator and embedder ids, the prompt hash and latency. It never logs the question or chunk text, which may contain personal data.
- [ ] **Track refusal rate by reason.** A rise in `no_relevant_context` means users ask about things the corpus does not cover, or retrieval broke. A rise in `uncited` means the model or prompt changed behaviour.
- [ ] **Sample and review.** Read a sample of real questions, answers and cited chunks every week. Turn the bad ones into golden questions.
- [ ] **Alert on the gate.** Run `make eval` in CI and after any model, prompt or index change.

## Reliability

- [ ] **Timeouts and bounded retries** on every model call. [rag/http.py](../rag/http.py) retries timeouts, 429 and 5xx with exponential backoff and jitter, and does not retry other 4xx.
- [ ] **A defined error.** `/ask` answers 502 `model_unavailable` when the model server fails, without leaking the underlying error.
- [ ] **Do not block the event loop.** The FastAPI app runs the synchronous pipeline in a worker thread.
- [ ] **Startup cost.** The app indexes the corpus at startup, which is fine for this corpus and wrong for a large one: index offline into pgvector or Qdrant and only connect at startup.

## Security

- [ ] **Retrieved text is untrusted.** A document can contain instructions aimed at the model (prompt injection). Keep it delimited as data, keep the model's permissions minimal, and never let an answer trigger an action without a check.
- [ ] **Validate input.** `/ask` limits question length and `top_k`.
- [ ] **Secrets from the environment only.** API keys are `SecretStr` settings read from the environment; `.env` is ignored by git.
- [ ] **Authentication and rate limiting** are not in this repository. Put the endpoint behind both before exposing it.
