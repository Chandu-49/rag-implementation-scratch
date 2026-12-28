from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(chunks: list[str]) -> list:

    embeddings_array = []

    for chunk in chunks:

        embedding = model.encode(chunk)

        embeddings_array.append(embedding)

    return embeddings_array


def generate_query_embedding(question: str):

    return model.encode(question)