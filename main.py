from app.document_loader import load_document
from app.chunker import chunk_document
from app.embeddings import create_embeddings, create_embedding
from app.vector_store import store_embeddings
from app.retriever import retrieve
from app.generator import generate_answer


def main():
    document = load_document("data/bank_faq.txt")

    chunks = chunk_document(document)

    print("Number of chunks:", len(chunks))

    embeddings = create_embeddings(chunks)

    print("Number of embeddings:", len(embeddings))

    vector_store = store_embeddings(chunks, embeddings)

    print("Vector store size:", len(vector_store))

    query = "How do I change my address?"

    query_embedding = create_embedding(query)

    best_chunk, best_score = retrieve(
        query_embedding,
        vector_store
    )

    print("\nQuery:")
    print(query)

    print("\nBest matching chunk:")
    print(best_chunk)

    print("\nSimilarity score:")
    print(best_score)

    answer = generate_answer(
    context=best_chunk,
    question=query
     )
    print("\nFinal answer:")
    print(answer)


if __name__ == "__main__":
    main()
