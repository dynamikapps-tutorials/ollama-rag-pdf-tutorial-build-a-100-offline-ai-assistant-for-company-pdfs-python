#!/usr/bin/env python3
import sys
from pypdf import PdfReader
import ollama
import chromadb

def extract_pages(pdf_path):
    reader = PdfReader(pdf_path)
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip().replace("\n", " ")
        pages.append((i, text))
    return pages

def embed(text, model="mxbai-embed-large"):
    # one input in, one vector out: take row 0 of "embeddings"
    return ollama.embed(model=model, input=text)["embeddings"][0]

def main():
    if len(sys.argv) < 3:
        print("Usage: python3 private_rag.py <pdf> <question>")
        sys.exit(1)
    pdf_path = sys.argv[1]
    question = sys.argv[2]
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="docs")
    for idx, text in extract_pages(pdf_path):
        collection.add(ids=[f"p{idx}"], embeddings=[embed(text)], documents=[text], metadatas=[{"page": idx}])
        print(f"Indexed page {idx}")
    print("Retrieving the best passages...")
    results = collection.query(query_embeddings=[embed(question)], n_results=3)
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    context_parts = []
    for d, m in zip(docs, metas):
        page = m["page"]
        context_parts.append(f"[Page {page}] {d}")
    context = "\n\n".join(context_parts)
    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use the provided context and always cite page numbers."},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    model = "qwen2.5:0.5b"
    try:
        resp = ollama.chat(model=model, messages=messages)
    except ollama.ResponseError as e:
        print("Chat error:", e.error)
        if e.status_code == 404:
            print(f"Model {model} not found locally - pulling now. This can take a minute or two...")
            ollama.pull(model)
            print(f"Pulled model {model}; retrying chat...")
            resp = ollama.chat(model=model, messages=messages)
        else:
            raise
    print("\nAnswer:\n")
    print(resp["message"]["content"])
    print("\nSources:")
    for m in metas:
        print("Source: Page", m["page"])

if __name__ == "__main__":
    main()
