from pathlib import Path

import pytest

from scripts import ask, show_chunks
from tests.conftest import CORPUS


def test_show_chunks_lists_every_chunker(capsys: pytest.CaptureFixture[str]) -> None:
    assert show_chunks.main([str(CORPUS / "billing.md")]) == 0

    out = capsys.readouterr().out
    for name in ("fixed", "recursive", "markdown", "sentence_window"):
        assert f"== {name}:" in out
    assert "[billing.md#refunds]" in out
    assert "context (" in out  # sentence-window chunks show their wider context


def test_show_chunks_full_output_for_one_chunker(capsys: pytest.CaptureFixture[str]) -> None:
    show_chunks.main([str(CORPUS / "billing.md"), "--chunker", "sentence_window", "--full"])

    out = capsys.readouterr().out
    assert "== fixed" not in out
    assert "Monthly plans can be refunded in full within 14 days of the first payment." in out


def test_ask_prints_answer_and_retrieved_chunks(
    clean_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert ask.main(["Can I pay with PayPal?"]) == 0
    out = capsys.readouterr().out
    assert "[1] billing.md#payment-methods" in out
    assert "Retrieved:" in out

    assert ask.main(["Does Acme Notes integrate with Slack?"]) == 0
    assert "(refused: no_relevant_context)" in capsys.readouterr().out
