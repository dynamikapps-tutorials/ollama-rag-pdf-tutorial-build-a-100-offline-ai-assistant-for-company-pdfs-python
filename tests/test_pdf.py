import sys

import pytest
from pypdf import PdfReader

import ingest_pdf
import private_rag
from conftest import run_main


def test_plain_sample_has_three_pages(plain_pdf):
    reader = PdfReader(plain_pdf)
    assert len(reader.pages) == 3
    assert "Sample document page 2" in reader.pages[1].extract_text()


def test_ingest_pdf_matches_the_video_output(plain_pdf, monkeypatch, capsys):
    run_main(ingest_pdf, monkeypatch, plain_pdf)
    expected = "".join(
        f"--- Page {i} ---\nSample document page {i} — this is an example line for page {i}.\n{{'page': {i}}}\n"
        for i in (1, 2, 3)
    )
    assert capsys.readouterr().out == expected


def test_handbook_pages(handbook):
    reader = PdfReader(handbook)
    assert len(reader.pages) == 3
    assert reader.pages[1].extract_text().startswith("Refund Policy\nCustomers can request a full refund")


def test_extract_pages_keeps_page_numbers(handbook):
    pages = private_rag.extract_pages(handbook)
    assert [p for p, _ in pages] == [1, 2, 3]
    assert pages[1][1] == ("Refund Policy Customers can request a full refund within 30 days of purchase. "
                           "Refunds go back to the original payment method within 5 business days.")
    assert all("\n" not in text for _, text in pages)


def test_ingest_pdf_usage(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["ingest_pdf.py"])
    with pytest.raises(SystemExit) as exc:
        ingest_pdf.main()
    assert exc.value.code == 1
    assert "Usage: python3 ingest_pdf.py <pdf>" in capsys.readouterr().out
