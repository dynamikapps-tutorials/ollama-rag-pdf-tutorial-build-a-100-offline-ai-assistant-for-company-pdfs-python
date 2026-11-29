import json

import chromadb
import ollama
import pytest

import answer_with_context
import ask
import index_embeddings
import private_rag
import query_docs
from conftest import run_main

REFUND = ("Refund Policy Customers can request a full refund within 30 days of purchase. "
          "Refunds go back to the original payment method within 5 business days.")
SHIPPING = "Shipping Policy Orders ship within 2 business days. Express shipping is available for an extra fee."
OFFICE = ("Acme Corp Employee Handbook Office hours are 9am to 5pm, Monday to Friday. "
          "Remote work needs manager approval.")


@pytest.fixture
def indexed(handbook, fake_ollama, monkeypatch, capsys):
    run_main(index_embeddings, monkeypatch, handbook)
    return capsys.readouterr().out


def test_index_embeddings_stores_one_vector_per_page(indexed):
    assert indexed == (
        "Added 3 vectors to collection (1024 dimensions each)\n"
        "Sample stored metadata:\n"
        f"{ {'id': 'page-1', 'page': 1, 'snippet': OFFICE[:120]} }\n"
        f"{ {'id': 'page-2', 'page': 2, 'snippet': REFUND[:120]} }\n"
        f"{ {'id': 'page-3', 'page': 3, 'snippet': SHIPPING[:120]} }\n"
    )
    col = chromadb.PersistentClient(path="chroma_db").get_collection(name="docs")
    assert col.count() == 3
    assert col.get(ids=["page-2"])["metadatas"] == [{"page": 2}]
    assert col.get(ids=["page-2"])["documents"] == [REFUND]


def test_query_docs_matches_the_video(indexed, monkeypatch, capsys):
    run_main(query_docs, monkeypatch, "--query", "Where is the refund policy?")
    out = capsys.readouterr().out
    assert out == (
        "documents: " + json.dumps([[REFUND, SHIPPING, OFFICE]], indent=1) + "\n"
        'metadatas: [[{"page": 2}, {"page": 3}, {"page": 1}]]\n'
        f"Top match snippet: {REFUND}\n"
        "Top match metadata: {'page': 2}\n"
    )


def test_query_docs_finds_shipping_page(indexed, monkeypatch, capsys):
    run_main(query_docs, monkeypatch, "--query", "How fast do orders ship? Express shipping?")
    assert "Top match metadata: {'page': 3}" in capsys.readouterr().out


def test_answer_prompt_carries_context_and_citations(indexed, fake_ollama, monkeypatch, capsys):
    run_main(answer_with_context, monkeypatch, "--question", "What is our refund policy?")
    model, messages = fake_ollama.chat_calls[-1]
    assert model == "qwen2.5:0.5b"
    assert messages == [
        {"role": "system", "content": "Use the following context to answer. Always cite the page number."},
        {"role": "user", "content": (f"Context:\n[Page 2] {REFUND}\n---\n[Page 3] {SHIPPING}\n---\n"
                                     f"[Page 1] {OFFICE}\nQuestion: What is our refund policy?")},
    ]
    assert capsys.readouterr().out == (
        "=== Answer ===\nRefunds are available within 30 days [Page 2].\n"
        "=== Sources ===\nSource: Page 2\nSource: Page 3\nSource: Page 1\n"
    )


def test_ask_top_match_matches_the_video(indexed, monkeypatch, capsys):
    run_main(ask, monkeypatch)
    assert capsys.readouterr().out == (
        "mxbai-embed-large turned the question into 1024 numbers\n"
        # [:60] ends on the space after "30"; the terminal shows it as trailing blank
        "Top match: {'page': 2} Refund Policy Customers can request a full refund within 30 \n"
    )


def test_ask_wrong_embedding_model_is_rejected(indexed, monkeypatch, capsys):
    with pytest.raises(Exception, match="expecting embedding with dimension of 1024, got 384"):
        run_main(ask, monkeypatch, "--embed-model", "all-minilm")
    assert "all-minilm turned the question into 384 numbers" in capsys.readouterr().out


def test_ask_model_not_pulled_is_404(indexed, monkeypatch):
    with pytest.raises(ollama.ResponseError) as exc:
        run_main(ask, monkeypatch, "--embed-model", "nomic-embed-text")
    assert exc.value.status_code == 404


def test_private_rag_end_to_end(handbook, fake_ollama, monkeypatch, capsys):
    run_main(private_rag, monkeypatch, handbook, "What is our refund policy?")
    assert capsys.readouterr().out == (
        "Indexed page 1\nIndexed page 2\nIndexed page 3\nRetrieving the best passages...\n"
        "\nAnswer:\n\nRefunds are available within 30 days [Page 2].\n"
        "\nSources:\nSource: Page 2\nSource: Page 3\nSource: Page 1\n"
    )
    model, messages = fake_ollama.chat_calls[0]
    assert model == "qwen2.5:0.5b"
    assert messages[0]["content"] == "You are a helpful assistant. Use the provided context and always cite page numbers."
    assert messages[1]["content"] == (f"Context:\n[Page 2] {REFUND}\n\n[Page 3] {SHIPPING}\n\n[Page 1] {OFFICE}"
                                      "\n\nQuestion: What is our refund policy?")
