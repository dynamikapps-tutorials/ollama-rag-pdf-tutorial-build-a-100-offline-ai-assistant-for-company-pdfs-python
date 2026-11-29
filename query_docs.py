import argparse
import json
import ollama
import chromadb

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    args = parser.parse_args()
    query = args.query

    # embed the question with the same model we indexed with
    response = ollama.embed(model="mxbai-embed-large", input=query)
    query_embedding = response["embeddings"][0]

    client = chromadb.PersistentClient(path="chroma_db")
    collection = client.get_collection(name="docs")

    # retrieve top 3 matches
    results = collection.query(query_embeddings=[query_embedding], n_results=3)

    print("documents:", json.dumps(results["documents"], indent=1))
    print("metadatas:", json.dumps(results["metadatas"]))

    # print top match plus page metadata
    print("Top match snippet:", results["documents"][0][0][:200])
    print("Top match metadata:", results["metadatas"][0][0])

if __name__ == "__main__":
    main()
