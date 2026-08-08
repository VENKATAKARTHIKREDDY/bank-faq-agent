
def chunk_document(document: str):
    chunks = document.split("\n\n")

    chunks = [chunk.strip() for chunk in chunks if chunk.strip()]

    return chunks
