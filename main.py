
from app.embeddings import create_embedding
from app.vector_store import store_embeddings
from app.retriever import retrieve
from app.generator import generate_answer
from app.storage import load_vector_store


def main():
    # 1. Load the saved vector store
    vector_store = load_vector_store(
        "data/vector_store.json"
    )

    print("Vector store size:", len(vector_store))

    # 2. Get question from user
    query = input("\nAsk your question: ")

    # 3. Create embedding for the user question
    query_embedding = create_embedding(query)

    # 4. Retrieve the most relevant FAQ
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

    # 5. Check whether a relevant FAQ was found
    if best_chunk is None:
        print("\nFinal answer:")
        print("I don't have enough information to answer that.")
        return

    # 6. Generate final answer using Gemini
    answer = generate_answer(
        context=best_chunk,
        question=query
    )

    print("\nFinal answer:")
    print(answer)


if __name__ == "__main__":
    main()
