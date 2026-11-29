import hashlib
import math
import os
import re
import sys
from pathlib import Path

# Keep Chroma quiet and offline-friendly during tests.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

import chromadb  # noqa: E402
import ollama  # noqa: E402
import pytest  # noqa: E402
from chromadb.api.client import SharedSystemClient  # noqa: E402

import make_pdf  # noqa: E402
import make_pdf_long  # noqa: E402
import make_pdf_plain  # noqa: E402

# Same sizes as the real models: mxbai-embed-large = 1024, all-minilm = 384.
MODEL_DIMS = {"mxbai-embed-large": 1024, "all-minilm": 384}


def fake_vector(text, dims):
    """Deterministic bag-of-words vector: each word hashes to one slot."""
    vec = [0.0] * dims
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        slot = int(hashlib.md5(word.encode()).hexdigest(), 16) % dims
        vec[slot] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeOllama:
    """Stands in for the Ollama server: records every call."""

    def __init__(self):
        self.embed_calls = []
        self.chat_calls = []
        self.pull_calls = []
        self.chat_replies = []  # items: dict reply or Exception to raise

    def embed(self, model, input, **kwargs):
        self.embed_calls.append((model, input))
        if model not in MODEL_DIMS:
            raise ollama.ResponseError(f'model "{model}" not found, try pulling it first', 404)
        return {"embeddings": [fake_vector(input, MODEL_DIMS[model])]}

    def chat(self, model, messages, **kwargs):
        self.chat_calls.append((model, messages))
        reply = self.chat_replies.pop(0) if self.chat_replies else None
        if isinstance(reply, Exception):
            raise reply
        return reply or {"message": {"content": "Refunds are available within 30 days [Page 2]."}}

    def pull(self, model, **kwargs):
        self.pull_calls.append(model)
        return {"status": "success"}


@pytest.fixture
def fake_ollama(monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(ollama, "embed", fake.embed)
    monkeypatch.setattr(ollama, "chat", fake.chat)
    monkeypatch.setattr(ollama, "pull", fake.pull)
    return fake


@pytest.fixture(autouse=True)
def workdir(tmp_path, monkeypatch):
    """Every test runs in its own folder with a fresh Chroma."""
    monkeypatch.chdir(tmp_path)
    SharedSystemClient.clear_system_cache()
    yield tmp_path
    SharedSystemClient.clear_system_cache()


@pytest.fixture
def handbook(workdir):
    """The 3-page Acme Corp handbook (make_pdf.py) used for most of the video."""
    make_pdf.make_pdf()
    return "sample.pdf"


@pytest.fixture
def plain_pdf(workdir):
    """The first, plain sample (make_pdf_plain.py) from the ingest_pdf.py demo."""
    make_pdf_plain.make_pdf()
    return "sample.pdf"


@pytest.fixture
def long_pdf(workdir):
    """Long pages, 30 numbered lines each (make_pdf_long.py), for the chunking demo."""
    make_pdf_long.make_pdf()
    return "sample.pdf"


def run_main(module, monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", [f"{module.__name__}.py", *args])
    module.main()
