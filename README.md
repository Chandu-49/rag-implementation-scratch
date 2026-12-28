# Retrieval-Augmented Generation (RAG) From Scratch Using Python

A hands-on implementation of **Retrieval-Augmented Generation (RAG)** using Python, built from the ground up to understand the core concepts behind modern AI-powered retrieval systems.

Instead of relying on high-level orchestration frameworks, this project implements the fundamental RAG components individually, including document processing, text chunking, embedding generation, vector similarity, semantic retrieval and LLM-based response generation.

The objective is to understand **how RAG works internally before moving to frameworks such as LangChain.**

---

## Project Overview

Large Language Models (LLMs) generate responses using the knowledge acquired during training. However, they may not have access to private, domain-specific or recently updated information.

Retrieval-Augmented Generation addresses this limitation by retrieving relevant information from an external knowledge source and providing it to the LLM as context.

This project demonstrates the complete RAG workflow using Python.

## Architecture

```mermaid
flowchart TD
    A[Source Documents] --> B[Document Loader]
    B --> C[Text Chunking]
    C --> D[Embedding Model]
    D --> E[Vector Representations]
    E --> F[Similarity Calculation]

    G[User Query] --> H[Query Embedding]
    H --> F

    F --> I[Relevant Chunk Retrieval]
    I --> J[Context Construction]
    J --> K[Gemini LLM]
    K --> L[Generated Response]
```

## Core Concepts Implemented

| Component | Implementation | Purpose |
|---|---|---|
| Document Loading | Python and document processing | Extract text from source documents |
| Text Chunking | Custom Python implementation | Divide large text into manageable chunks |
| Embeddings | Sentence Transformers | Convert text into numerical vectors |
| Vector Operations | NumPy | Perform mathematical operations on vectors |
| Similarity Search | Cosine Similarity | Identify semantically relevant chunks |
| Response Generation | Google Gemini API | Generate answers using retrieved context |

---

## Project Structure

```text
Basic-RAG/
│
├── documents/
│   └──                 # Source documents
│
├── .venv/              # Local virtual environment (not committed)
├── .env                # API credentials (not committed)
├── .gitignore
│
├── document_loader.py  # Loads and extracts document content
├── chunking.py         # Splits documents into smaller chunks
├── embedding.py        # Generates text embeddings
├── cosine_similarity.py
│                       # Calculates cosine similarity
├── config.py           # Configuration and environment variables
├── Main.py             # Main RAG pipeline execution
│
├── requirements.txt    # Project dependencies
└── README.md
```

---

## Understanding the RAG Pipeline

### 1. Document Loading

The source document is loaded and its text content is extracted.

The extracted content becomes the input for the next stage of the pipeline.

### 2. Text Chunking

Large documents are divided into smaller, manageable text segments called **chunks**.

Why is chunking necessary?

- Embedding entire documents can make retrieval less precise.
- Smaller chunks allow the system to retrieve specific information.
- Chunking helps keep the context supplied to the LLM relevant.

Overlapping chunks can preserve contextual information across chunk boundaries.

### 3. Embedding Generation

Text chunks are converted into numerical vector representations using the Sentence Transformers model:

`all-MiniLM-L6-v2`

Each generated embedding contains 384 dimensions.

These vectors represent semantic information, allowing the system to compare the meaning of text rather than relying only on exact keyword matches.

### 4. Understanding Vector Similarity

To retrieve relevant information, the system compares the query embedding against the stored document embeddings.

This implementation uses **Cosine Similarity**.

#### Dot Product

The dot product measures the combined alignment of two vectors:

\[
A \cdot B = \sum_{i=1}^{n} A_i B_i
\]

It is also expressed geometrically as:

\[
A \cdot B = \|A\|\|B\|\cos(\theta)
\]

#### Vector Magnitude

The magnitude represents the length of a vector:

\[
\|A\| = \sqrt{\sum_{i=1}^{n} A_i^2}
\]

#### Cosine Similarity

Cosine similarity measures the angle-based similarity between two vectors:

\[
\text{Similarity}(A,B) =
\frac{A \cdot B}{\|A\|\|B\|}
\]

The result generally ranges from -1 to 1.

For semantic embeddings, higher scores generally indicate greater semantic similarity.

**Why cosine similarity?**

Unlike the raw dot product, cosine similarity normalizes for vector magnitude. This makes it useful when comparing the direction of embedding vectors.

### 5. Semantic Retrieval

When a user submits a question:

1. The question is converted into an embedding using the same embedding model.
2. Its similarity is calculated against the document chunk embeddings.
3. The chunks are ranked by similarity.
4. The most relevant chunks are selected.
5. Their original text is retrieved and prepared as context.

An important distinction: the similarity score is a measure of vector similarity, not a probability that the retrieved text is correct.

### 6. Context Construction

The original text associated with the retrieved embeddings is collected.

The retrieved text, rather than the numerical embeddings, is supplied to the language model as context.

### 7. Response Generation

The user question and retrieved context are passed to the Google Gemini API.

Gemini generates a response using the supplied information.

This is the generation stage of the RAG pipeline.

---

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/<repository-name>.git
cd <repository-name>
```

### 2. Create a Virtual Environment

**Windows:**

```powershell
python -m venv .venv
.venv\Scripts\activate
```

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

Install the required Python packages:

```bash
python -m pip install -r requirements.txt
```

### Requirements

The project uses the following dependencies:

| Package | Purpose |
|---|---|
| `numpy` | Numerical and vector operations |
| `python-dotenv` | Environment variable management |
| `google-genai` | Google Gemini API integration |
| `sentence-transformers` | Text embedding generation |

---

## Environment Variables

Create a `.env` file in the project root.

Refer to `.env.example` for the required environment variable format.

```env
GOOGLE_API_KEY=YOUR_GOOGLE_API_KEY
```

Get your API key from [Google AI Studio](https://aistudio.google.com/).

**Important:** Never commit your actual `.env` file or expose your API key in your source code or public repository.

---

## Running the Project

After installing the dependencies and configuring your API key, run:

```bash
python Main.py
```

The main file executes the RAG pipeline.

---

## Key Technical Takeaways

Through this implementation, the project explores:

- Why document chunking is necessary for retrieval.
- How text is converted into high-dimensional embedding vectors.
- How dot products and vector magnitudes work.
- How cosine similarity measures semantic similarity.
- Why cosine similarity is useful for comparing embeddings.
- How query embeddings are compared with document embeddings.
- How retrieved vector indices map back to their original text chunks.
- Why similarity scores are not probabilities.
- How relevant context is constructed and passed to an LLM.
- How retrieval and generation work together in a RAG system.

---

## Future Improvements

The next stage of this learning journey is to explore more advanced RAG architectures and frameworks.

- [ ] Implement a RAG pipeline using LangChain.
- [ ] Introduce a vector database such as ChromaDB.
- [ ] Build a Streamlit-based user interface.
- [ ] Support multiple document uploads.
- [ ] Implement source citations.
- [ ] Add conversational memory.
- [ ] Explore hybrid search.
- [ ] Experiment with reranking.


---

## Learning Approach

This project follows a fundamentals-first principle approach:

**Understand the internals → Implement the components → Explore framework abstractions → Build production-oriented applications.**

The goal is not just to build a RAG application, but to understand the engineering concepts that make retrieval-augmented systems work.

---

