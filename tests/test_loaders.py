from pathlib import Path

import pytest

from rag.loaders import UnsupportedFileError, load_directory, load_file


def _minimal_pdf(text: str) -> bytes:
    """A one-page PDF with a text layer, built by hand so the test needs no PDF writer."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (
        len(objects) + 1,
        xref,
    )
    return bytes(out)


def test_load_file_markdown_keeps_headings_and_normalises_newlines(tmp_path: Path) -> None:
    (tmp_path / "a.md").write_bytes(b"# Title\r\n\r\nBody text.\r\n")

    doc = load_file(tmp_path / "a.md", tmp_path)

    assert doc.id == "a.md"
    assert doc.text == "# Title\n\nBody text.\n"
    assert len(doc.version) == 12


def test_load_file_version_changes_when_content_changes(tmp_path: Path) -> None:
    path = tmp_path / "a.txt"
    path.write_text("one", encoding="utf-8")
    first = load_file(path, tmp_path).version
    path.write_text("two", encoding="utf-8")

    assert load_file(path, tmp_path).version != first


def test_load_file_pdf_extracts_text_layer(tmp_path: Path) -> None:
    (tmp_path / "policy.pdf").write_bytes(_minimal_pdf("Refunds within 14 days"))

    doc = load_file(tmp_path / "policy.pdf", tmp_path)

    assert "Refunds within 14 days" in doc.text


def test_load_file_unknown_suffix_raises(tmp_path: Path) -> None:
    (tmp_path / "image.png").write_bytes(b"\x89PNG")

    with pytest.raises(UnsupportedFileError, match="png"):
        load_file(tmp_path / "image.png", tmp_path)


def test_load_directory_sorts_skips_unsupported_and_empty(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.md").write_text("# B\n\nbee", encoding="utf-8")
    (tmp_path / "a.txt").write_text("ay", encoding="utf-8")
    (tmp_path / "empty.md").write_text("  \n", encoding="utf-8")
    (tmp_path / "notes.docx").write_bytes(b"ignored")

    docs = load_directory(tmp_path)

    assert [d.id for d in docs] == ["a.txt", "sub/b.md"]
