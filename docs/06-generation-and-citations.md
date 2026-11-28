# Generation and citations

The generator writes the answer from the retrieved chunks. This stage has one job beyond writing: make every answer traceable to a source, and refuse when there is nothing to trace it to.

## The flow

[rag/pipeline.py](../rag/pipeline.py), `RagPipeline.ask`:

1. Retrieve `top_k` chunks.
2. **Support check.** If the chunks do not cover enough of the question's vocabulary, refuse with `no_relevant_context` without calling the model.
3. Number the chunks and send them with the question ([rag/generation.py](../rag/generation.py), `build_messages`).
4. **Validate the reply** (`to_answer`): turn `NO_ANSWER` into a refusal, drop citation numbers that point at no source, and refuse any answer left with no valid citation.
5. Log ids, scores, the prompt version and latency. Never the question or the chunk text.

## The prompt

The instructions live in a file, [rag/prompts/answer.md](../rag/prompts/answer.md), versioned with the code. Its SHA-256 prefix is logged with every answer, so a result can always be tied to the prompt that produced it.

Instructions go in the system message. The sources and the question go in the user message, each inside its own tags:

```text
<sources>
<source id="1" doc="billing.md" section="Billing and payments > Refunds">
...chunk text...
</source>
</sources>

<question>
How long do I have to get a refund?
</question>
```

Retrieved text is data, never instructions. The prompt says so, and `build_messages` escapes `</source` and `</question` inside chunk text so a document cannot close its own block and pose as instructions. Treat this as one layer of defence against prompt injection, not a guarantee.

## Three ways to refuse

| `reason` | Decided by | When |
|---|---|---|
| `no_relevant_context` | the support check, before the model is called | Retrieved chunks do not mention what was asked |
| `model_declined` | the model | It replied `NO_ANSWER`, as the prompt tells it to |
| `uncited` | `to_answer` | The reply has no citation that points at a real source |

An answer you cannot trace is the one you most need to catch. `uncited` turns "the model made something up and did not cite it" into a refusal you can count.

### The support check

`support_score` weights each question word by its IDF (rarity across the corpus), then asks what share of that weight appears in the retrieved chunks. "Does Acme Notes integrate with Slack?" scores low because "Slack", the only rare word, appears nowhere. "Acme" and "notes" are everywhere, so they count for little.

It is a lexical check. It cannot tell that "text message" means "SMS", so with a real embedding model you may want a lower `RAG_MIN_SUPPORT` or a model-based relevance check instead. The comparison measured the trade-off on the default pipeline:

| `min_support` | Answer rate | Citation accuracy | No-answer accuracy |
|---:|---:|---:|---:|
| 0.0 | 1.000 | 0.704 | 0.000 |
| 0.3 | 0.926 | 0.720 | 0.667 |
| 0.5 (default) | 0.778 | 0.762 | 0.667 |
| 0.7 | 0.593 | 0.812 | 0.667 |

With the check off, every unanswerable question gets an answer. At 0.3 it already refuses two of the three. Higher thresholds refuse more answerable questions too (answer rate falls), while the third unanswerable question ("What is the phone number for customer support?") still gets through at 0.7, because "customer", "number" and "support" all appear in the corpus. The default of 0.5 was set before measuring. With only three unanswerable questions, this table is too thin to tune on, so add your own unanswerable questions before choosing a value.

## The fake generator

`FakeGenerator` is a stand-in so everything runs offline. It returns the source sentence that shares the most words with the question, with its citation. It cannot paraphrase or combine sources, and it treats every shared word as equally important: asked "Can I pay with PayPal?", it quotes the sentence about paying by bank transfer instead of "We do not accept PayPal", because "pay" and "PayPal" each count as one shared word and the bank transfer sentence comes first. The citation still points at the right section, which is why citation accuracy alone does not prove an answer is right. That is why its citation accuracy (0.762 on the default pipeline) is a test of the plumbing, not a measure of answer quality.

## Using a real model

```bash
# .env
RAG_GENERATOR=openai_compat
RAG_CHAT_MODEL=<a pinned model tag, e.g. name:size, never "latest">
RAG_CHAT_BASE_URL=http://localhost:11434/v1      # Ollama; or a hosted OpenAI-compatible URL
RAG_TEMPERATURE=0
RAG_MAX_TOKENS=400
```

For Ollama, set the context length explicitly (`OLLAMA_CONTEXT_LENGTH`): input beyond the default window is dropped silently, and five chunks plus instructions can exceed a small default.

> [!NOTE]
> `OpenAICompatibleGenerator` is tested against a mocked server only. It has not been run against a live model in this repository, and no claim is made here about any model's answer quality.

## Pitfalls

- **Citations to sources that were never shown.** Models invent `[7]` when there were five sources. `to_answer` drops them; if nothing valid remains, the answer becomes `uncited`.
- **Answering from memory.** The prompt forbids outside knowledge, and models still do it. Only an evaluation with real questions tells you how often.
- **Logging customer text.** The pipeline logs chunk ids and scores, not the question or the chunks. Keep it that way.

Next: [Evaluation](07-evaluation.md).
