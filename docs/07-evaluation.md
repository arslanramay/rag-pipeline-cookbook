# Evaluation

Every other guide ends with "measure it". This is how. Evaluate retrieval separately from generation: when an answer is wrong, you need to know whether the right chunk was never found or was found and misused.

## The golden set

[evals/golden.jsonl](../evals/golden.jsonl) holds 30 questions about the bundled corpus: 27 answerable and 3 that the corpus cannot answer. Each line looks like this:

```json
{"id": "q01", "question": "How long do I have to get a refund on a monthly plan?",
 "evidence": [{"doc": "billing.md", "quote": "Monthly plans can be refunded in full within 14 days of the first payment"}],
 "expected_chunk_ids": ["billing.md#refunds"]}
```

- **`evidence`** is an exact quote from the corpus. A chunk counts as relevant if its context covers at least half of the quote. That works for every chunker, which is what makes the comparison fair.
- **`expected_chunk_ids`** are the ids you would write by hand for the default `markdown` chunker. A test checks that they match what the quotes resolve to, so the two cannot drift apart.
- A question that needs two facts lists two pieces of evidence (q27 needs one from billing and one from data retention).
- Unanswerable questions have no evidence. They test the refusal path.

The questions were written before any retrieval code existed, so they were not tuned to a method. Some use the documents' words, some deliberately do not ("declined card" for "payment fails"), and the corpus includes near-miss and outdated pages as distractors.

## Metrics

[evals/metrics.py](../evals/metrics.py). Each metric takes the ranked chunk ids and the question's *relevance groups*: one set of acceptable chunk ids per piece of evidence.

| Metric | Question it answers |
|---|---|
| Hit rate@k | Did anything useful make the top k? |
| Recall@k | What share of the needed evidence made the top k? |
| MRR | How high was the first useful chunk? 1 means first, 0.5 second |
| nDCG@k | Like recall, but rewards ranking useful chunks higher |

Groups keep the numbers honest with overlapping chunks: if the same sentence sits in two fixed-size windows, retrieving both still counts as one piece of evidence, not two.

Answer metrics (end to end, with the configured generator):

| Metric | Meaning |
|---|---|
| Answer rate | Answerable questions that got an answer rather than a refusal |
| Citation accuracy | Answered questions whose citations include a relevant chunk |
| No-answer accuracy | Unanswerable questions that were correctly refused |

## The quality gate

```bash
make eval
```

This runs the configured pipeline over the golden set, prints every metric and every failing question, and exits non-zero if any metric falls below [evals/thresholds.toml](../evals/thresholds.toml). The default offline pipeline measured:

| Metric | Measured | Threshold |
|---|---:|---:|
| Recall@5 | 0.9259 | 0.92 |
| MRR | 0.7870 | 0.78 |
| nDCG@5 | 0.8131 | 0.80 |
| Answer rate | 0.7778 | 0.77 |
| Citation accuracy | 0.7619 | 0.75 |
| No-answer accuracy | 0.6667 | 0.66 |

The thresholds sit just under the measured values, so losing even one question fails the gate. When a change improves a score, raise the floor in the same pull request. Never lower it to make a change pass.

In CI, run `make eval` next to `make test`. A test ([tests/test_evals.py](../tests/test_evals.py)) already runs the gate on every `make test`.

The per-question list is as useful as the totals. On the default pipeline, q02 ("What happens to our workspace if the card keeps getting declined?") misses the top 5 because the documents say "fails", not "declined". That is a vocabulary gap a semantic embedding model or a query rewrite should close, and a good first experiment.

## Comparing configurations

```bash
make compare
```

[evals/compare.py](../evals/compare.py) runs every chunker with every retriever, a chunk-size sweep and a no-answer threshold sweep, and writes [results/comparison.md](../results/comparison.md) with the date, Python and numpy versions. It takes seconds, so run it before and after any retrieval change.

## Growing the golden set

- **Add every production failure.** A wrong answer that a user reported becomes a golden question, the way a bug becomes a regression test.
- **Write questions the way users ask them**, including the wrong words. Questions copied from the documents' wording make every method look good.
- **Keep unanswerable questions**, at least one in ten. Without them, you cannot see whether the system makes things up.
- **Re-label when you re-chunk.** Quotes survive a chunker change; chunk ids do not.

## What this evaluation does not do

- **Judge answer quality.** There is no model-graded correctness or faithfulness check, only citations and refusals. With a real generator, add one: a rubric, a judge model, and a sample of judgments checked by a person.
- **Generalise.** 27 answerable questions over 12 short documents show how techniques behave relative to each other. One question moves recall@5 by about 0.037. Your corpus needs its own golden set.

Next: [Production checklist](08-production-checklist.md).
