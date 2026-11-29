import argparse
import ollama
import chromadb

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embed-model", default="mxbai-embed-large")
    args = parser.parse_args()
    question = "Where is the refund policy?"
    # the question must be embedded by the same model that embedded the pages
    vector = ollama.embed(model=args.embed_model, input=question)["embeddings"][0]
    print(f"{args.embed_model} turned the question into {len(vector)} numbers")
    collection = chromadb.PersistentClient(path="chroma_db").get_collection(name="docs")
    results = collection.query(query_embeddings=[vector], n_results=1)
    print("Top match:", results["metadatas"][0][0], results["documents"][0][0][:60])

if __name__ == "__main__":
    main()
