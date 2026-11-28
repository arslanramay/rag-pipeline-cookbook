# Retrieval: dense, sparse and hybrid

Retrieval picks the handful of chunks the model will read. If the right chunk is not among them, no prompt and no model can produce a grounded answer. Most "the model is wrong" bugs in RAG are retrieval bugs.

## Three retrievers

All three live in [rag/retrieval.py](../rag/retrieval.py) behind one method, `retrieve(query, k)`.

| Retriever | How it ranks | Good at | Weak at |
|---|---|---|---|
| Dense | Cosine similarity between the query vector and chunk vectors | Paraphrases, synonyms, other languages (with a real model) | Exact identifiers, rare names, codes |
| Sparse (BM25) | Rare query words that appear, often, in short chunks | Error codes, product names, header names, numbers | Different words for the same thing |
| Hybrid | Runs both and merges the rankings with reciprocal rank fusion | Getting both kinds of match into the top k | Can rank below the better retriever at position 1 |

## BM25, written out

[rag/keyword.py](../rag/keyword.py) implements BM25 in about 40 lines so every term of the formula is visible. For a query term *t* and chunk *d*:

```text
idf(t)     = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
score(t,d) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))
```

- `idf` rewards rare words. "AN-4033" appears in one chunk; "notes" appears in most.
- `k1` (1.5) controls how quickly repeating a word stops adding score.
- `b` (0.75) controls how much long chunks are penalised.

This is the Lucene form of IDF, which never goes negative. A test checks one score against a hand computation.

Tokenising ([rag/text.py](../rag/text.py)) lowercases, drops a short stopword list and strips English plurals (Harman's S-stemmer), so "plan" matches "plans". The stopword list deliberately keeps "not" and "no": in policy questions, negation is the answer.

## Reciprocal rank fusion

Cosine similarities and BM25 scores live on different scales, and normalising one against the other is fragile. Reciprocal rank fusion (RRF, Cormack et al., 2009) ignores scores and uses ranks:

```text
fused(chunk) = sum over retrievers of 1 / (60 + rank of chunk in that retriever)
```

A chunk ranked 1st by one retriever and 2nd by the other (1/61 + 1/62) beats a chunk ranked 1st by only one (1/61). Each retriever is asked for 20 candidates (`candidate_k`), more than the final k, so a chunk ranked 8th by one method and 2nd by the other still gets fused.

The fused scores are small numbers around 0.03. That is normal for RRF and says nothing about confidence.

## What the comparison measured

From [results/comparison.md](../results/comparison.md). Remember that "dense" here means the offline lexical hashing embedder, not a semantic model.

| Chunker | Recall@5 dense | sparse | hybrid | Recall@1 dense | sparse | hybrid |
|---|---:|---:|---:|---:|---:|---:|
| `fixed` | 0.889 | 0.926 | **0.963** | **0.648** | 0.630 | **0.648** |
| `recursive` | 0.926 | 0.963 | **1.000** | 0.537 | **0.778** | 0.611 |
| `markdown` | **0.926** | 0.889 | **0.926** | 0.611 | **0.778** | 0.648 |
| `sentence_window` | 0.815 | **0.907** | 0.889 | 0.593 | **0.704** | 0.593 |

Two honest findings:

1. **Hybrid finds the most evidence in the top 5.** Its recall@5 is at least as high as dense for every chunker, and higher than sparse for three of the four. Since the generator reads all five chunks, this is the number that matters most for answers.
2. **Hybrid is not best at position 1.** BM25 alone puts the right chunk first more often for three of four chunkers (with `markdown`: 0.778 against 0.648). RRF averages the two rankings, so when one retriever is much weaker, it drags the fused ranking's top position down. With a real embedding model the dense side should be stronger and the picture may change. That is a hypothesis to measure, not a result this repository shows.

## Query rewriting

`RagPipeline` takes a `rewriter`: a function from the question to a list of search queries. Each query is retrieved separately and the lists are fused with RRF. Uses:

- Expanding acronyms and product nicknames.
- Mapping user words to document words ("text message" to "SMS"); `glossary_rewriter` is a small offline example.
- Asking an LLM for paraphrases (multi-query retrieval) or for a hypothetical answer to embed (HyDE).

Keep the original question in the list, so a bad rewrite can only add results, never remove the ones the user's own words would have found.

Query rewriting is **not measured** here. A glossary written while looking at the golden questions would leak the answers into the test and inflate the numbers. Build yours from real search logs and measure it on questions it was not built from.

## Pitfalls

- **Judging retrieval by the final answer.** A good model can paper over bad retrieval on easy questions and fail on hard ones. Measure retrieval on its own; see [Evaluation](07-evaluation.md).
- **Too small a k.** If the answer is often at rank 6, raising k from 5 to 8 may help more than any model change. Check recall@k at several k.
- **Too large a k.** Every extra chunk costs tokens and gives the model one more chance to latch onto the wrong passage.
- **Stale near-duplicates.** The corpus includes a legacy v1 API page that gives an outdated rate limit, and the question "How many API calls can one token make per minute?" retrieves it. See [freshness](08-production-checklist.md#freshness).

Next: [Reranking](05-reranking.md).
