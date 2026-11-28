# RAG Pipeline Cookbook: Build Retrieval-Augmented Generation from Scratch in Python

How to build a RAG (retrieval-augmented generation) pipeline from scratch, written the way a backend engineer would: small Python modules with tests, a FastAPI endpoint, Postgres and Qdrant adapters, retrieval metrics, and a quality gate that fails the build when answers get worse.

It runs offline by default, with a deterministic embedder and a stand-in generator, so you can clone it, run every stage and read the tests in a few minutes. Point it at Ollama or any OpenAI-compatible server when you want real models.

It is a reference, not a framework. Each technique is one short file you can read in a sitting and lift into your own service. It is for backend engineers building a RAG pipeline in Python, with PostgreSQL and pgvector, Qdrant or plain numpy as the vector store.

## What questions does this cookbook answer?

- How do I split documents into chunks, and which chunking strategy works best?
- Do I need a vector database, or is numpy enough?
- What is hybrid search, and is BM25 still worth it next to embeddings?
- How do I make the model cite its sources and say "I don't know"?
- How do I evaluate a RAG pipeline, and stop it getting worse without anyone noticing?

## Contents

- [What questions does this cookbook answer?](#what-questions-does-this-cookbook-answer)
- [Quick start](#quick-start)
- [The pipeline](#the-pipeline)
- [Techniques and what they measured](#techniques-and-what-they-measured)
- [Project layout](#project-layout)
- [Using real models](#using-real-models)
- [Vector stores](#vector-stores)
- [Evaluation and the quality gate](#evaluation-and-the-quality-gate)
- [Tests and checks](#tests-and-checks)
- [FAQ](#faq)
- [What this does not cover](#what-this-does-not-cover)
- [Roadmap](#roadmap)
- [Related repositories](#related-repositories)
- [License](#license)

## Quick start

You need Python 3.12 or newer and `make`. From a clone of this repository:

```bash
make install    # creates .venv and installs the package with dev tools
make test       # 124 tests in a few seconds, no network
make eval       # scores the pipeline on the golden set; fails below the thresholds
make ask        # asks one question from the command line
```

`make ask` asks "How long do I have to get a refund on a monthly plan?" and prints the answer, its citation, and every chunk the generator was shown:

```text
Monthly plans can be refunded in full within 14 days of the first payment. [1]
  [1] billing.md#refunds

Retrieved:
  1. billing.md#refunds  score=0.0328
  2. faq.md#how-do-i-contact-support  score=0.0323
  3. billing.md#discounts  score=0.0310
  4. data-retention.md#version-history  score=0.0308
  5. faq.md#can-i-use-acme-notes-for-free  score=0.0306
```

Ask your own with `make ask QUESTION="Does Acme Notes integrate with Slack?"`. That one is refused, because nothing in the corpus mentions Slack.

To serve the API:

```bash
make run        # serves on http://127.0.0.1:8181
```

Then, in another terminal:

```bash
curl -s localhost:8181/ask -H "Content-Type: application/json" \
  -d '{"question": "How long are audit log entries kept?", "top_k": 2}'
```

```json
{"answer":"Audit log entries are kept for 400 days and can be streamed to a SIEM over a webhook. [1]","answered":true,"reason":null,"citations":[{"number":1,"chunk_id":"security.md#audit-log","doc_id":"security.md","heading":"Security and compliance > Audit log","snippet":"Security and compliance > Audit log\n\nBusiness workspaces have an audit log of sign-ins, permission changes, exports and deletions. Audit log entries are kept for 400 days and can be streamed to a SIEM over a webhook."}],"sources":[{"chunk_id":"security.md#audit-log","doc_id":"security.md","score":0.032787},{"chunk_id":"admin-guide.md#using-the-audit-log","doc_id":"admin-guide.md","score":0.032258}]}
```

A refusal has `"answered": false` and a `reason`: `no_relevant_context`, `model_declined` or `uncited`. `GET /healthz` reports the number of indexed chunks, and interactive docs are at `http://127.0.0.1:8181/docs`.

The bundled corpus in [corpus/billing.md](corpus/billing.md) and the other files in `corpus/` are documentation for **Acme Notes**, a fictional note-taking product, so every answer can be checked against the text.

## The pipeline

```mermaid
flowchart LR
    A["Files<br/>.md .txt .pdf"] --> B["Loaders"]
    B --> C["Chunker<br/>fixed, recursive,<br/>markdown, sentence window"]
    C --> D["Embedder"]
    D --> E["Vector store<br/>numpy, Qdrant, pgvector"]
    C --> F["BM25 index"]
    Q["Question"] --> R["Query rewrite<br/>(optional)"]
    R --> G["Dense search"]
    R --> H["BM25 search"]
    E --> G
    F --> H
    G --> I["Reciprocal rank fusion"]
    H --> I
    I --> J["Reranker<br/>(optional)"]
    J --> K{"Support check"}
    K -- "too little" --> N["Refuse<br/>no_relevant_context"]
    K -- "enough" --> L["Generator<br/>numbered sources"]
    L --> M{"Valid citations?"}
    M -- "yes" --> O["Answer with citations"]
    M -- "no" --> P["Refuse<br/>uncited or model_declined"]
```

Each stage has a guide in [docs/](docs/README.md):

1. [Ingestion and chunking](docs/01-ingestion-and-chunking.md)
2. [Embeddings](docs/02-embeddings.md)
3. [Storage](docs/03-storage.md)
4. [Retrieval: dense, sparse and hybrid](docs/04-retrieval.md)
5. [Reranking](docs/05-reranking.md)
6. [Generation and citations](docs/06-generation-and-citations.md)
7. [Evaluation](docs/07-evaluation.md)
8. [Production checklist](docs/08-production-checklist.md): freshness, access control, cost, caching, observability

## Techniques and what they measured

Every number below comes from [results/comparison.md](results/comparison.md), produced by `make compare` over 27 answerable golden questions. "Dense" means the offline hashing embedder, which matches words and word fragments, not meaning. A corpus this small shows how techniques behave relative to each other; it does not predict your numbers. One question is worth about 0.037 of recall.

| Technique | File | Measured on the golden set |
|---|---|---|
| Fixed-size chunks with overlap | [rag/chunking.py](rag/chunking.py) | 200 to 400 characters lifted recall@1 from 0.481 to 0.648 (hybrid); 1600 reached recall@5 1.000 but sent the generator 6284 characters per question against 1926 at 400 |
| Recursive splitting | [rag/chunking.py](rag/chunking.py) | Highest recall@5 in the grid with hybrid retrieval: 1.000 |
| Heading-aware Markdown chunks | [rag/chunking.py](rag/chunking.py) | Recall@5 0.926 with hybrid, one question behind fixed-size (0.963), while sending about 40% less text (1442 against 2386 characters) |
| Sentence windows | [rag/chunking.py](rag/chunking.py) | Lowest on this corpus: recall@5 0.889 with hybrid, and 241 chunks to embed against 69 for headings |
| BM25 keyword search | [rag/keyword.py](rag/keyword.py) | Best at rank 1 for three of four chunkers; with heading chunks, recall@1 0.778 against 0.611 for dense |
| Hybrid search (RRF) | [rag/retrieval.py](rag/retrieval.py) | Recall@5 at least equal to dense for every chunker and higher than BM25 for three of four; below BM25 at rank 1 for three of four |
| No-answer check | [rag/pipeline.py](rag/pipeline.py) | Off: 0 of 3 unanswerable questions refused. At the default 0.5: 2 of 3 refused, 77.8% of answerable questions answered |
| Citation validation | [rag/generation.py](rag/generation.py) | Answers without a valid citation become refusals; tested, and 76.2% of the fake generator's answers cite a relevant chunk |
| Cross-encoder reranking | [rag/retrieval.py](rag/retrieval.py) | Not measured: needs a model download |
| Query rewriting | [rag/retrieval.py](rag/retrieval.py) | Not measured: a glossary written from the golden questions would leak the answers |
| pgvector store | [rag/stores/pgvector.py](rag/stores/pgvector.py) | Not run: see [Vector stores](#vector-stores) |

The default pipeline (heading-aware chunks, hybrid retrieval, `min_support` 0.5) was chosen before anything was measured and has not been tuned to the golden set. On this corpus BM25 alone is better at rank 1; hybrid finds more of the evidence in the top 5, which is what the generator reads. The [retrieval guide](docs/04-retrieval.md#what-the-comparison-measured) discusses why.

## Project layout

| Path | What is there |
|---|---|
| [rag/loaders.py](rag/loaders.py) | Markdown, text and PDF loading |
| [rag/chunking.py](rag/chunking.py) | The four chunkers |
| [rag/embeddings.py](rag/embeddings.py) | Hashing, OpenAI-compatible and sentence-transformers embedders |
| [rag/stores/base.py](rag/stores/base.py), [memory.py](rag/stores/memory.py), [qdrant.py](rag/stores/qdrant.py), [pgvector.py](rag/stores/pgvector.py) | In-memory numpy, Qdrant and pgvector stores |
| [rag/keyword.py](rag/keyword.py) | BM25 |
| [rag/retrieval.py](rag/retrieval.py) | Dense, sparse and hybrid retrievers, RRF, query rewriting, reranker |
| [rag/generation.py](rag/generation.py) | Prompt building, citation checks, fake and OpenAI-compatible generators |
| [rag/pipeline.py](rag/pipeline.py) | Index once, then retrieve, check support, generate, validate |
| [rag/api.py](rag/api.py) | FastAPI: `POST /ask`, `GET /healthz` |
| [rag/config.py](rag/config.py), [rag/factory.py](rag/factory.py) | Settings from the environment and the one place that wires implementations together |
| [rag/prompts/answer.md](rag/prompts/answer.md) | The system prompt, versioned with the code |
| [evals/golden.jsonl](evals/golden.jsonl), [evals/run.py](evals/run.py), [evals/compare.py](evals/compare.py) | Golden set, metrics, quality gate, comparison |
| [scripts/show_chunks.py](scripts/show_chunks.py), [scripts/ask.py](scripts/ask.py) | `show_chunks` (how each chunker splits a file) and `ask` |
| [corpus/billing.md](corpus/billing.md) and the other files in `corpus/` | The bundled documents |
| [results/comparison.md](results/comparison.md), [results/comparison.json](results/comparison.json), [results/eval-default.json](results/eval-default.json) | Measured comparison and gate output, with date and versions |

## Using real models

Every setting is listed with its default in [.env.example](.env.example) and [rag/config.py](rag/config.py). Copy it to `.env` and uncomment what you need. For a local Ollama:

```bash
RAG_EMBEDDER=openai_compat
RAG_EMBEDDING_MODEL=<an embedding model tag you have pulled; pin it, never "latest">
RAG_GENERATOR=openai_compat
RAG_CHAT_MODEL=<a chat model tag, e.g. name:size>
# Both base URLs default to http://localhost:11434/v1
```

For a hosted OpenAI-compatible API, set `RAG_EMBEDDING_BASE_URL`, `RAG_CHAT_BASE_URL` and the two `..._API_KEY` settings. For local models without a server, `pip install -e ".[local-models]"` and set `RAG_EMBEDDER=sentence_transformers`; the same extra enables `RAG_RERANKER=cross_encoder`.

Then run `make eval` and `make compare` and compare the numbers with the committed ones in [results/comparison.md](results/comparison.md).

> [!NOTE]
> The model adapters are tested against mocked HTTP servers and stub models, which pins the requests they send and how they read replies. They have not been run against a live model in this repository. Before relying on them, run `make ask` with your settings and read the answer and its citations.

## Vector stores

| Store | Setting | Status |
|---|---|---|
| In-memory numpy | `RAG_VECTOR_STORE=memory` (default) | Tested; used by every eval |
| Qdrant, local mode | `RAG_VECTOR_STORE=qdrant`, optional `RAG_QDRANT_PATH` | Tested in memory and on disk; a test checks it ranks exactly like numpy |
| Postgres + pgvector | `RAG_VECTOR_STORE=pgvector`, `RAG_PGVECTOR_URL` | **Not run.** SQL builders are unit-tested; the round trip is not |

To try pgvector, with Docker running:

```bash
make db-up      # Postgres 18 with pgvector on localhost:5433
RAG_TEST_PGVECTOR_URL=postgresql://rag:rag@localhost:5433/rag make test
```

The integration test drops and recreates the `rag_chunks` table, which is why it reads its own variable. Point it only at a throwaway database. The schema, with comments, is in [sql/schema.sql](sql/schema.sql).

## Evaluation and the quality gate

[evals/golden.jsonl](evals/golden.jsonl) has 30 questions: 27 answerable, each with exact evidence quotes and expected chunk ids, and 3 the corpus cannot answer. `make eval` scores the configured pipeline and exits non-zero if any metric drops below [evals/thresholds.toml](evals/thresholds.toml):

```text
  retrieval.recall_at_1          0.6481
  retrieval.recall_at_3          0.8889
  retrieval.recall_at_5          0.9259
  retrieval.hit_rate_at_5        0.9259
  retrieval.mrr                  0.7870
  retrieval.ndcg_at_5            0.8131
  answers.answer_rate          0.7778
  answers.citation_accuracy    0.7619
  answers.no_answer_accuracy   0.6667
```

It also lists every question that failed and why. The [evaluation guide](docs/07-evaluation.md) explains the metrics, how relevance works across chunkers, and how to grow the set.

## Tests and checks

```bash
make test       # pytest with coverage; fails under the floor in pyproject.toml
make lint       # ruff check, ruff format --check, mypy --strict
make compare    # rewrites results/ from a fresh run
make chunks     # prints how every chunker splits corpus/billing.md
```

Tests need no network, no keys and no running services. HTTP adapters are tested with `httpx.MockTransport`, the API in-process with FastAPI's test client, and Qdrant in local mode. The pgvector integration test is skipped unless `RAG_TEST_PGVECTOR_URL` is set.

Checked on Python 3.12.16, 3.13.18 and 3.15.2: tests, mypy, ruff and the quality gate pass on all three.

## FAQ

### What is a RAG pipeline?

A RAG (retrieval-augmented generation) pipeline looks up the passages of your documents that relate to a question and gives only those to a language model, which writes an answer from them. Here the steps are: load and chunk the files, embed the chunks, store them, search with BM25 and embeddings, merge the rankings, check there is enough support, generate an answer with numbered sources, and validate the citations. The [pipeline diagram](#the-pipeline) shows each stage.

### What chunking strategy should I use for RAG?

There is no universal answer, but there is a shape. Very small chunks lose context and rank worse: on this corpus, 200-character fixed chunks reached recall@1 0.481 against 0.648 at 400. Big chunks find more evidence but make the model read much more: 1600-character chunks reached recall@5 1.000 while sending more than three times the text of 400-character ones. Start by splitting on your documents' own structure (headings, paragraphs), cap sections somewhere around 500 to 1,200 characters, and measure with `make compare` on your own golden set. See [Ingestion and chunking](docs/01-ingestion-and-chunking.md).

### Do I need a vector database, or is PostgreSQL with pgvector enough?

Not to start. An exact search over a numpy matrix handles tens of thousands of chunks in one process. Move to pgvector when you need the index to persist, be shared between processes, or be filtered by tenant or permission alongside your other data. Move to a dedicated vector database such as Qdrant at millions of vectors or for heavy filtering. All three are behind the same interface here, so switching is one setting. See [Storage](docs/03-storage.md).

### What is hybrid search in RAG?

Running keyword search (BM25) and embedding search side by side and merging their rankings, here with reciprocal rank fusion. BM25 catches exact terms such as error codes and product names that embeddings blur; embeddings catch paraphrases that keywords miss. On this corpus, hybrid put more of the needed evidence in the top 5 than either method alone for most chunkers, but BM25 alone was better at rank 1. See [Retrieval](docs/04-retrieval.md).

### How do I evaluate a RAG pipeline?

Separately for retrieval and generation. Write golden questions with the exact passage that answers each one, include questions your documents cannot answer, then measure recall@k, MRR and nDCG for retrieval and citation accuracy and refusals for answers. Put thresholds on those numbers and fail CI when they drop, the way a test suite fails on a regression. See [Evaluation](docs/07-evaluation.md).

### Why is my RAG giving wrong answers?

Check these in order, using the retrieved chunks that `make ask` and `/ask` return:

1. **The answer was never retrieved.** The right chunk is not in the top k. Fix chunking, add BM25 (hybrid), raise k, or rewrite the query. Vocabulary gaps are common: golden question q02 says "declined" where the document says "fails", and it misses the top 5.
2. **A wrong or outdated chunk was retrieved.** The corpus includes a legacy API page with an old rate limit that a current question retrieves. Remove or mark superseded documents.
3. **The answer was retrieved but not used.** Check the prompt, the context length (Ollama silently drops input beyond its window) and whether the model cites what it says.
4. **There was no answer to find.** Without a no-answer path the model invents one. Refuse when retrieval does not support the question.

## What this does not cover

- **Semantic results.** Committed numbers use a lexical hashing embedder. No real embedding or chat model was run, and nothing here claims anything about any model's quality.
- **Model-graded answer evaluation.** Answers are checked for citations and refusals, not correctness or faithfulness.
- **Multi-turn chat.** Each question stands alone; there is no conversation memory or question condensing.
- **OCR, tables in PDFs and images.** PDFs are read through their text layer only.
- **Incremental indexing.** The API indexes the corpus at startup. The [production checklist](docs/08-production-checklist.md#freshness) describes per-document re-indexing.
- **Authentication, rate limiting and access control.** The checklist says where they go; none is implemented.
- **Agentic or graph RAG, fine-tuning embeddings, multilingual corpora.**
- **LLM frameworks.** No LangChain or LlamaIndex: plain Python, httpx and numpy, so every step is visible.

## Roadmap

- A TypeScript version with the same modules, golden set and metrics (Node.js, Postgres with pgvector). Planned, not built.
- Committed comparison results with a pinned local embedding model next to the offline ones.
- Model-graded faithfulness checks with a written rubric.
- Measured reranking with a small cross-encoder.

## Related repositories

- [llm-evals-and-guardrails-guide](https://github.com/arslanramay/llm-evals-and-guardrails-guide) — go here for more on evaluating RAG and defending it against prompt injection
- [production-ai-backend](https://github.com/arslanramay/production-ai-backend) — go here for the FastAPI service concerns this repo leaves out: API keys, rate limits, idempotency and retries
- [mcp-server-cookbook](https://github.com/arslanramay/mcp-server-cookbook) — go here to expose a retrieval tool to AI clients over the Model Context Protocol
- [ai-agent-frameworks-compared](https://github.com/arslanramay/ai-agent-frameworks-compared) — go here to choose a framework when an agent needs to call a search tool
- [ai-engineering-toolkit](https://github.com/arslanramay/ai-engineering-toolkit) — go here for a wider list of RAG, vector database and LLM tools

## License

[MIT](LICENSE)
