import math


def cosine_similarity(vector_a, vector_b):
    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(
        sum(a * a for a in vector_a)
    )

    magnitude_b = math.sqrt(
        sum(b * b for b in vector_b)
    )

    if magnitude_a == 0 or magnitude_b == 0:
        return 0.0

    return dot_product / (magnitude_a * magnitude_b)


def retrieve(query_embedding, vector_store, top_k=3, threshold=0.70):
    scored_items = []

    for item in vector_store:
        score = cosine_similarity(
            query_embedding,
            item["embedding"]
        )

        scored_items.append({
            "chunk": item["chunk"],
            "score": score
        })

    scored_items.sort(
        key=lambda item: item["score"],
        reverse=True
    )

    filtered_items = [
        item for item in scored_items
        if item["score"] >= threshold
    ]

    return filtered_items[:top_k]
