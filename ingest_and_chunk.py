from pypdf import PdfReader
import ollama
import chromadb
import sys

def chunk_text(text, chunk_size=1000, overlap=200):
    if not text:
        return []
    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(text), step):
        chunk = text[start:start + chunk_size]
        if not chunk:
            break
        chunks.append((start, chunk))
    return chunks

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 ingest_and_chunk.py <pdf>")
        sys.exit(1)
    pdf_path = sys.argv[1]
    reader = PdfReader(pdf_path)
    client = chromadb.Client()
    collection = client.get_or_create_collection(name="docs_chunks")
    total_chunks = 0
    for page_idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip().replace("\n", " ")
        chunks = chunk_text(text)
        metas = []
        for idx, (offset, chunk) in enumerate(chunks, start=1):
            resp = ollama.embed(model="mxbai-embed-large", input=chunk)
            embedding = resp["embeddings"][0]
            doc_id = f"p{page_idx}-c{idx}"
            collection.add(ids=[doc_id], embeddings=[embedding], documents=[chunk], metadatas=[{"page": page_idx, "chunk": idx, "offset": offset}])
            metas.append({"id": doc_id, "page": page_idx, "chunk": idx, "offset": offset})
            total_chunks += 1
        print(f"Page {page_idx} -> {len(chunks)} chunks")
        for m in metas[:3]:
            print("  ", m)
    print(f"Total chunks added: {total_chunks}")

if __name__ == "__main__":
    main()
