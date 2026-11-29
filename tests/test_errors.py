import os
import subprocess
import sys

import ollama
import pytest

import private_rag
from conftest import PROJECT_DIR, run_main

# A port nothing listens on, so the real Ollama client cannot connect.
DEAD_OLLAMA = "http://127.0.0.1:11999"


def run_script(name, *args, cwd):
    env = {**os.environ, "OLLAMA_HOST": DEAD_OLLAMA, "ANONYMIZED_TELEMETRY": "False"}
    return subprocess.run(
        [sys.executable, "-u", str(PROJECT_DIR / name), *args],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=120,
    )


def test_ask_without_ollama_gives_friendly_message(workdir):
    result = run_script("ask.py", cwd=workdir)
    assert result.returncode != 0
    last = result.stderr.strip().splitlines()[-1]
    assert last.startswith("ConnectionError: Failed to connect to Ollama")
    assert "running and accessible" in last


def test_private_rag_without_ollama_gives_friendly_message(handbook, workdir):
    result = run_script("private_rag.py", handbook, "What is our refund policy?", cwd=workdir)
    assert result.returncode != 0
    assert "Failed to connect to Ollama" in result.stderr.strip().splitlines()[-1]


def test_private_rag_missing_pdf(workdir):
    result = run_script("private_rag.py", "missing.pdf", "anything", cwd=workdir)
    assert result.returncode != 0
    assert "FileNotFoundError" in result.stderr
    assert "missing.pdf" in result.stderr


def test_private_rag_usage(monkeypatch, capsys):
    with pytest.raises(SystemExit) as exc:
        run_main(private_rag, monkeypatch, "only-one-arg.pdf")
    assert exc.value.code == 1
    assert "Usage: python3 private_rag.py <pdf> <question>" in capsys.readouterr().out


def test_private_rag_pulls_missing_chat_model_and_retries(handbook, fake_ollama, monkeypatch, capsys):
    fake_ollama.chat_replies = [
        ollama.ResponseError('model "qwen2.5:0.5b" not found, try pulling it first', 404),
        {"message": {"content": "Pulled and answered."}},
    ]
    run_main(private_rag, monkeypatch, handbook, "What is our refund policy?")
    out = capsys.readouterr().out
    assert fake_ollama.pull_calls == ["qwen2.5:0.5b"]
    assert len(fake_ollama.chat_calls) == 2
    assert 'Chat error: model "qwen2.5:0.5b" not found' in out
    assert "not found locally - pulling now" in out
    assert "Pulled and answered." in out


def test_private_rag_reraises_other_chat_errors(handbook, fake_ollama, monkeypatch):
    fake_ollama.chat_replies = [ollama.ResponseError("server busy", 500)]
    with pytest.raises(ollama.ResponseError) as exc:
        run_main(private_rag, monkeypatch, handbook, "What is our refund policy?")
    assert exc.value.status_code == 500
    assert fake_ollama.pull_calls == []
