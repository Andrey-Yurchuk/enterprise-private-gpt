from pathlib import Path
from uuid import UUID

import pytest
from pypdf import PdfWriter

from enterprise_gpt.adapters.file_document_loader import FileDocumentLoader
from enterprise_gpt.adapters.langchain_text_splitter import LangChainTextSplitter
from enterprise_gpt.domain.document import Document

CORPUS = Path(__file__).resolve().parents[1] / "data" / "documents"


def test_loader_extracts_pdf_text_and_preserves_page_numbers() -> None:
    pages = FileDocumentLoader().load(CORPUS / "labor_rules.pdf")

    assert [page.page for page in pages] == [1, 2, 3, 4, 5]
    assert all(page.source == "labor_rules.pdf" for page in pages)
    assert "31 календарный день" in " ".join(pages[1].text.split())


@pytest.mark.parametrize("filename", ["policy.md", "policy.TXT"])
def test_loader_reads_utf8_text_as_one_document(tmp_path: Path, filename: str) -> None:
    path = tmp_path / filename
    contents = "# Командировки\n\nТекст регламента."
    path.write_text(contents, encoding="utf-8-sig")

    assert FileDocumentLoader().load(path) == [Document(contents, filename)]


def test_loader_rejects_unsupported_extensions(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Неподдерживаемый формат"):
        FileDocumentLoader().load(tmp_path / "policy.csv")


def test_blank_pdf_page_does_not_create_a_chunk(tmp_path: Path) -> None:
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    writer.write(path)

    [blank] = FileDocumentLoader().load(path)

    assert blank.page == 1
    assert LangChainTextSplitter().split(blank) == []


def test_splitter_has_stable_ids_and_preserves_pdf_page_metadata() -> None:
    splitter = LangChainTextSplitter(chunk_size=30, chunk_overlap=5)
    text = "Первое предложение. Второе предложение. Третье предложение."
    first_page = Document(text, "policy.pdf", 1)
    second_page = Document(text, "policy.pdf", 2)

    first_chunks = splitter.split(first_page)
    second_chunks = splitter.split(second_page)

    assert [chunk.text for chunk in first_chunks] == [
        "Первое предложение.",
        "Второе предложение.",
        "Третье предложение.",
    ]
    assert first_chunks == splitter.split(first_page)
    assert [chunk.chunk_index for chunk in first_chunks] == [0, 1, 2]
    assert all(chunk.page == 1 and chunk.source == "policy.pdf" for chunk in first_chunks)
    assert all(chunk.page == 2 and chunk.source == "policy.pdf" for chunk in second_chunks)
    assert len({UUID(chunk.id) for chunk in first_chunks + second_chunks}) == 6


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (10, -1), (10, 10), (10, 11)])
def test_splitter_rejects_invalid_size_or_overlap(size: int, overlap: int) -> None:
    with pytest.raises(ValueError, match="Перекрытие"):
        LangChainTextSplitter(chunk_size=size, chunk_overlap=overlap)
