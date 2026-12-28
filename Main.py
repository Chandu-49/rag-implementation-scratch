
from embedding import model, generate_embeddings
from document_loader import load_text_file
from chunking import chunk_text
from cosine_similarity import cosine_similarity
from config import client


# 1. Retrieve the most relevant chunk
def retrieve_relevant_chunk(question, chunks, embeddings_array):

    request_embedding = model.encode(question)

    cosine_similarity_array = []

    for vector_b in embeddings_array:

        similarity = cosine_similarity(
            request_embedding,
            vector_b
        )

        cosine_similarity_array.append(similarity)

    highest_similarity_index = cosine_similarity_array.index(
        max(cosine_similarity_array)
    )

    relevant_chunk = chunks[highest_similarity_index]

    return relevant_chunk


# 2. Generate answer using Gemini
def generate_answer(question, context):

    prompt = f"""
    You are a helpful assistant.

    Answer the user's question using only the provided context.

    If the answer is not available in the context,
    say: "The information is not available in the document."

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text


# 3. Main application
def main():

    question = input("\nAsk a question about your document: ")

    if not question.strip():
        print("\nPlease enter a valid question.")
        return

    print("\nLoading document...")

    text = load_text_file("documents/Sample.txt")

    print("\nSplitting document into chunks...")

    chunks = chunk_text(
        text,
        chunk_size=200,
        overlap=50
    )

    if not chunks:
        print("\nThe document is empty. No chunks were generated.")
        return

    print(f"Total chunks generated: {len(chunks)}")

    print("\nGenerating document embeddings...")

    embeddings_array = generate_embeddings(chunks)

    print("\nSearching through the document...")

    relevant_chunk = retrieve_relevant_chunk(
        question,
        chunks,
        embeddings_array
    )

    print("\nRelevant context retrieved successfully!")

    print("\nGenerating answer using Gemini...")

    answer = generate_answer(
        question,
        relevant_chunk
    )

    print("\n----- FINAL ANSWER -----")
    print(answer)


if __name__ == "__main__":
    main()
