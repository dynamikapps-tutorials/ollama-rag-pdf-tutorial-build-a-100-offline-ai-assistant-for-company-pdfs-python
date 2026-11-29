from pypdf import PdfReader
import ollama
import chromadb
import sys

def main():
    if len(sys.argv) < 2:
        print("Usage: python3 index_embeddings.py <pdf>")
        sys.exit(1)
    pdf_path = sys.argv[1]
    reader = PdfReader(pdf_path)
    # persistent client: the vectors are saved to ./chroma_db for the next scripts
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_or_create_collection(name="docs")
    added = 0
    stored_metas = []
    for index, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip().replace("\n", " ")
        # ollama.embed returns {"embeddings": [[...]]}: one vector per input
        resp = ollama.embed(model="mxbai-embed-large", input=text)
        embedding = resp["embeddings"][0]
        doc_id = f"page-{index}"
        collection.add(ids=[doc_id], embeddings=[embedding], documents=[text], metadatas=[{"page": index}])
        stored_metas.append({"id": doc_id, "page": index, "snippet": text[:120]})
        added += 1
    print(f"Added {added} vectors to collection ({len(embedding)} dimensions each)")
    print("Sample stored metadata:")
    for m in stored_metas[:3]:
        print(m)

if __name__ == "__main__":
    main()
