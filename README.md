# Ollama RAG PDF: a 100% offline assistant for company PDFs (Python)

Ask questions about your own PDFs (a company handbook, a policy, a manual) and
get answers with page citations, entirely on your own machine. No cloud, no
API key, no cost.

How it works:

1. **Read the PDF** page by page with `pypdf`, keeping each page number.
2. **Chunk** long pages into overlapping pieces (1000 characters, 200 overlap).
3. **Embed** each page or chunk with the local `mxbai-embed-large` model and
   store the vectors in **ChromaDB**.
4. **Query**: embed the question with the same model and pull the closest pages.
5. **Answer**: hand those pages to the local chat model `qwen2.5:0.5b` and ask
   it to cite page numbers.

Video: https://www.youtube.com/watch?v=UtWaGKIy60g

## Prerequisites

- Python 3.10 or newer (`python3 --version`)
- About 8 GB of RAM and 5 GB of free disk. A CPU is enough, no GPU needed.
- [Ollama](https://ollama.com/download) installed and running (`ollama serve`,
  or just open the Ollama app), then pull the two models:

```bash
ollama pull mxbai-embed-large   # embedding model (669 MB)
ollama pull qwen2.5:0.5b        # chat model (397 MB)
ollama list
```

## Install

<!-- reelez:setup -->
```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --quiet --upgrade pip
python -m pip install --quiet -r requirements-dev.txt
```
<!-- reelez:end -->

(`requirements.txt` holds just the app; `requirements-dev.txt` adds `pytest`.)

## Make a sample PDF

Each script below writes a 3-page `sample.pdf` (reportlab is only needed for these):

```bash
python3 make_pdf.py         # Acme Corp employee handbook: office hours (p1), refund policy (p2), shipping (p3)
python3 make_pdf_plain.py   # one example line per page, used for the very first step
python3 make_pdf_long.py    # long pages (30 numbered lines each), used for the chunking step
```

`make_pdf.py` (the handbook) is the one used for most of the tutorial. All
three write the same file name, so run the one you need right before the step
that uses it, or point every script at your own PDF.

## Run each part

```bash
# 1. Print each page's text and page number
python3 make_pdf_plain.py && python3 ingest_pdf.py sample.pdf

# Switch to the handbook for steps 2-4, 6 and 7
python3 make_pdf.py

# 2. Embed every page into ChromaDB (saved in ./chroma_db)
python3 index_embeddings.py sample.pdf

# 3. Find the pages closest to a question
python3 query_docs.py --query "Where is the refund policy?"

# 4. Answer with the local chat model, citing pages
python3 answer_with_context.py --question "What is our refund policy?"

# 5. Split long pages into overlapping chunks and embed each chunk (in memory)
python3 make_pdf_long.py && python3 ingest_and_chunk.py sample.pdf   # 11 chunks

# Back to the handbook
python3 make_pdf.py

# 6. The full private RAG script: index, retrieve, answer, cite.
#    If the chat model is missing it pulls it for you and retries.
python3 private_rag.py sample.pdf "What is our refund policy?"

# 7. Show the top match for "Where is the refund policy?"
python3 ask.py
```

Run `index_embeddings.py` once before `query_docs.py`, `answer_with_context.py`
and `ask.py`: those three read the `chroma_db` folder it creates.

Two quiet mistakes that never show an error:

- **A page prints no text.** The PDF is probably a scan (a picture of a page).
  pypdf only reads real text, so run it through OCR first, then index it.
- **You edit the PDF, re-index, and nothing changes.** `collection.add` never
  overwrites an id that is already stored. Delete `chroma_db/` and re-index, or
  use `collection.upsert` instead of `add` in your own project.

## Common errors

| What you see | Why | Fix |
| --- | --- | --- |
| `ConnectionError: Failed to connect to Ollama...` | Ollama is not running | Start it with `ollama serve` (or the app) |
| `ResponseError: model "all-minilm" not found` (404) | The model was never pulled | `ollama pull all-minilm` |
| `Collection expecting embedding with dimension of 1024, got 384` | You asked with a different embedding model than the one that built the index | Ask with the same model: `python3 ask.py` (defaults to `mxbai-embed-large`) |

Try them yourself:

```bash
OLLAMA_HOST=http://127.0.0.1:11999 python3 ask.py   # no server on that port
python3 ask.py --embed-model all-minilm             # 404, then 384 vs 1024 after pulling it
```

## Tests

The test suite runs without Ollama. A tiny deterministic fake embedding
replaces the Ollama calls, so it checks PDF page extraction, the chunk overlap
math, storing and querying ChromaDB, the prompt sent to the chat model, and
the error paths (missing PDF, Ollama unreachable, model not pulled, wrong
embedding size).

<!-- reelez:run -->
```bash
. .venv/bin/activate
python -m pytest -q
```
<!-- reelez:end -->

## Sources

- Ollama embedding models: https://ollama.com/blog/embedding-models
- pypdf text extraction: https://pypdf.readthedocs.io/en/stable/user/extract-text.html
- Ollama Python library: https://github.com/ollama/ollama-python

License: MIT
