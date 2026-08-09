from document_loader import load_document
from chunker import chunk_document
from embeddings import create_embeddings
from vector_store import store_embeddings
from storage import save_vector_store


def main():
    document = load_document("data/bank_faq.txt")

    chunks = chunk_document(document)

    print("Number of chunks:", len(chunks))

    embeddings = create_embeddings(chunks)

    print("Number of embeddings:", len(embeddings))

    vector_store = store_embeddings(chunks, embeddings)

    print("Vector store size:", len(vector_store))

    save_vector_store(
        vector_store,
        "data/vector_store.json"
    )

    print("Vector store saved.")


if __name__ == "__main__":
    main()
