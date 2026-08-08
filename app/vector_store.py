"""

                  Vector DB
                       │
      ┌────────────────┼────────────────┐
      ↓                ↓                ↓
Savings FAQ       ATM FAQ          Address FAQ
embedding         embedding        embedding


Create vector database
Store embeddings
Store FAQ chunks
Search similar chunks



"""

def store_embeddings(chunks, embeddings):
    vector_store = []

    for chunk, embedding in zip(chunks, embeddings):
        vector_store.append({
            "chunk": chunk,
            "embedding": embedding
        })

    return vector_store