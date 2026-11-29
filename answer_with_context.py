import argparse
import ollama
import chromadb

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--question", required=True)
    args = parser.parse_args()
    question = args.question

    # embed the question and retrieve the top 3 pages
    q_emb = ollama.embed(model="mxbai-embed-large", input=question)["embeddings"][0]
    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_collection(name="docs")
    results = collection.query(query_embeddings=[q_emb], n_results=3)
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    # build a combined context string with page citations
    parts = []
    for text, meta in zip(docs, metas):
        page = meta["page"]
        parts.append(f"[Page {page}] {text}")
    retrieved_texts = "\n---\n".join(parts)

    messages = [
        {"role": "system", "content": "Use the following context to answer. Always cite the page number."},
        {"role": "user", "content": f"Context:\n{retrieved_texts}\nQuestion: {question}"},
    ]
    resp = ollama.chat(model="qwen2.5:0.5b", messages=messages)

    print("=== Answer ===")
    print(resp["message"]["content"])
    print("=== Sources ===")
    for meta in metas:
        page = meta["page"]
        print(f"Source: Page {page}")

if __name__ == "__main__":
    main()
