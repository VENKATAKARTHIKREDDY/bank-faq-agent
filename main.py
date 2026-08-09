
from app.embeddings import create_embedding
from app.vector_store import store_embeddings
from app.retriever import retrieve
from app.generator import generate_answer
from app.storage import load_vector_store


def main():
    # Load the saved vector store once
    vector_store = load_vector_store(
        "data/vector_store.json"
    )

    print("Bank FAQ Assistant")
    print("Type 'exit' to quit.")

    while True:
        query = input("\nAsk your question: ").strip()

        # Exit the application
        if query.lower() == "exit":
            print("\nGoodbye!")
            break

        # Ignore empty questions
        if not query:
            print("Please enter a question.")
            continue

        # Create embedding for the user question
        query_embedding = create_embedding(query)

        # Retrieve the most relevant FAQ
        best_chunk, best_score = retrieve(
            query_embedding,
            vector_store
        )

        # If no relevant FAQ was found
        if best_chunk is None:
            print("\nAnswer:")
            print("I don't have enough information to answer that.")
            continue

        # Generate final answer
        answer = generate_answer(
            context=best_chunk,
            question=query
        )

        print("\nAnswer:")
        print(answer)


if __name__ == "__main__":
    main()
