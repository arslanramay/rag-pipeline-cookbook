# Contributing

Issues and pull requests are welcome. This is a reference project, so the bar is clarity: a change should make RAG easier to learn from the code, not just add features.

## Setup

```bash
make install
make test
make lint
make eval
```

All four must pass before a pull request is reviewed.

## What a good change looks like

- **Small and focused.** One technique or one fix per pull request.
- **Measured.** A change to chunking, retrieval, the prompt or the no-answer check comes with `make eval` before and after, and `make compare` if it affects the comparison. Commit the regenerated [results/](results/) in the same pull request.
- **Honest numbers.** Quote only what a run printed. If a score improves, raise the floor in [evals/thresholds.toml](evals/thresholds.toml); never lower a threshold to make a change pass.
- **Tested both ways.** A new guard gets a test for the allowed case and the rejected case. Before you push, remove the guard and confirm the test fails.
- **No network in tests.** Use the hashing embedder, the fake generator, `httpx.MockTransport` or Qdrant's local mode.
- **Typed.** `mypy --strict` passes; no new `Any` without a reason.
- **Comments say why.** Leave out comments that repeat what the code does.

## Changing the golden set

- Add a question when you find a failure, the way a bug gets a regression test.
- Evidence must be an exact quote that occurs once in its document. `make test` checks this.
- Update `expected_chunk_ids` for the `markdown` chunker; `make test` checks they match the quotes.
- Do not reword a question to make it pass.

## Commit messages

[Conventional Commits](https://www.conventionalcommits.org/): `feat(retrieval): add metadata boost reranker`, `fix(chunking): keep fenced code blocks whole`.

## Secrets

Never commit a real key, a `.env` file or a log containing one. [.env.example](.env.example) holds placeholders only.
