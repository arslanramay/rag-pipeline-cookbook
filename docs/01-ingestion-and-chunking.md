# Ingestion and chunking

Ingestion turns files into text. Chunking cuts that text into the pieces that get embedded, retrieved and shown to the model. Chunking is the stage people tune least and the one that most often decides whether the right text can be found at all.

## Loading

[rag/loaders.py](../rag/loaders.py) has one function per format and nothing else:

| Format | Loader | Notes |
|---|---|---|
| Markdown | `load_markdown` | Kept as-is: the heading-aware chunker needs the `#` markers |
| Plain text | `load_text` | Line endings normalised so offsets match on every platform |
| PDF | `load_pdf` | Text layer only, via `pypdf`. Scanned PDFs come back empty and need OCR |

Every `Document` gets an `id` (its path relative to the corpus folder) and a `version` (a short SHA-256 of its text). Both are copied onto every chunk. The version is what lets you find chunks that came from an old copy of a file; see [freshness](08-production-checklist.md#freshness).

Loaders only extract text. Cleaning, splitting and enrichment happen later, so a loader bug and a chunking bug never look the same.

## Why offsets, not strings

Every chunker in [rag/chunking.py](../rag/chunking.py) works on character offsets into the document. A chunk records `start` and `end` for the text that is indexed and `context_start` and `context_end` for the text the generator reads. Two things depend on this:

- **Citations** can point at the exact place in the source, not just the file.
- **Evaluation** can say "this chunk contains the answer" for any chunker, because the golden set stores evidence as quotes and quotes can be located by offset. See [Evaluation](07-evaluation.md).

## The four chunkers

See them side by side on one document:

```bash
make chunks                                              # corpus/billing.md, every chunker
.venv/bin/python -m scripts.show_chunks corpus/api.md --chunker markdown --full
```

| Chunker | How it splits | Strength | Weakness |
|---|---|---|---|
| `fixed` | Every ~500 characters, 100 overlapping, ends moved back to whitespace | Predictable size and cost | Cuts sentences, tables and sections in half |
| `recursive` | Paragraphs, then lines, then sentences, then words; small pieces packed back up to 500 | Keeps paragraphs whole | Ignores headings; a heading can end up at the bottom of the previous chunk |
| `markdown` | One chunk per section, with the heading path in front; sections over 1,200 characters go through `recursive` | Each chunk is about one topic and says which | Needs documents with real structure |
| `sentence_window` | One sentence per chunk; the generator sees one sentence either side | Sharp matching | Many tiny chunks; a lone sentence often lacks the words that identify its topic |

`make chunks` shows the recursive chunker's weakness directly: in `billing.md`, the line `## Refunds` ends up as the last line of the chunk about changing plans, and the refund text starts the next chunk without its heading.

### The heading path

The `markdown` chunker puts the breadcrumb at the top of each chunk's text:

```text
Billing and payments > Refunds

Monthly plans can be refunded in full within 14 days of the first payment. ...
```

A section whose body never repeats its topic word still matches a question about that topic, because the heading supplies it. This is the cheapest form of what is sometimes called contextual chunk headers.

## What the comparison measured

From [results/comparison.md](../results/comparison.md), with the hybrid retriever and the offline embedder:

| Chunker | Chunks | Recall@1 | Recall@5 | Characters the generator reads at k = 5 |
|---|---:|---:|---:|---:|
| `fixed` | 51 | 0.648 | 0.963 | 2386 |
| `recursive` | 54 | 0.611 | 1.000 | 1831 |
| `markdown` | 69 | 0.648 | 0.926 | 1442 |
| `sentence_window` | 241 | 0.593 | 0.889 | 1175 |

What to take from it:

- **Recall alone flatters big chunks.** `fixed` finds slightly more of the evidence in the top 5 than `markdown` (0.963 against 0.926: one question in 27), but sends the generator about 65% more text to get it. More text costs more tokens and gives the model more irrelevant material to be misled by.
- **Sentence windows lost on this corpus.** 241 chunks to embed, and the lowest recall at 5. Short policy sentences ("SMS codes are not supported because they can be intercepted") often lack the words that say what topic they belong to.
- **No chunker wins everything.** That is the usual result, and the reason to measure on your own documents.

### Chunk size

The size sweep (hybrid retriever) shows the trade-off directly:

| Chunker | Size | Chunks | Recall@1 | Recall@5 | Characters at k = 5 |
|---|---:|---:|---:|---:|---:|
| `fixed` | 200 | 127 | 0.481 | 0.870 | 967 |
| `fixed` | 400 | 65 | 0.648 | 0.963 | 1926 |
| `fixed` | 800 | 33 | 0.685 | 0.944 | 3515 |
| `fixed` | 1600 | 18 | 0.685 | 1.000 | 6284 |

Going from 200 to 400 characters lifted recall@1 from 0.481 to 0.648. Beyond 400 the gains are small, while the text sent to the model keeps growing: 1600-character chunks cost about three times as much context as 400-character ones for a one-question gain at 5. For `markdown`, sizes of 800 and 1600 give identical results because no section in this corpus is longer than 800 characters, so nothing is split.

## Pitfalls

- **Overlap is not free.** A 20% overlap stores and embeds a fifth of the corpus twice and can return two near-identical chunks in the top k.
- **Tables.** Fixed-size chunking cuts tables across chunks, separating rows from their header. The heading-aware and recursive chunkers keep rows whole because they split on line breaks first.
- **Duplicate ids.** `chunk_documents` refuses two chunks with the same id, because a citation to an ambiguous id is useless.
- **Re-chunking changes ids.** If you change the chunker or its size, re-embed everything and update any stored chunk ids, including the ones in your golden set.

Next: [Embeddings](02-embeddings.md).
