# PDF Question-Answering RAG Chatbot

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/UDAYNANNAKA/rag-/blob/main/rag.ipynb)

A lightweight **Retrieval-Augmented Generation (RAG)** pipeline built from scratch in Python to chat with PDF documents. Instead of relying on heavy orchestration frameworks, this project implements each stage of the RAG workflow—PDF parsing, overlapping text chunking, dense vector embeddings, cosine-similarity retrieval, and grounded LLM generation—directly using core libraries.

---

## Architecture & Workflow

1. **PDF Ingestion (`PyMuPDF`)** — Uploads a PDF in Google Colab and extracts text page-by-page while preserving page metadata.
2. **Text Chunking** — Splits extracted text into overlapping chunks (`chunk_size = 800`, `overlap = 120`) to maintain context across boundaries.
3. **Vector Embeddings (`SentenceTransformers`)** — Encodes all chunks into dense vector representations using `sentence-transformers/all-MiniLM-L6-v2`.
4. **Semantic Retrieval (`scikit-learn`)** — Embeds the user query and ranks chunks by `cosine_similarity`, returning the top-k (`top_k = 4`) most relevant passages with page numbers and similarity scores.
5. **Grounded Generation (`google-genai`)** — Constructs a context-grounded prompt with `[Page X]` citations and generates answers using Gemini (`gemini-3.8-flash`), instructing the model to rely strictly on the retrieved context.
6. **Interactive Q&A Loop** — Provides an interactive prompt loop to ask follow-up questions about the uploaded PDF until `exit`.

---

## Tech Stack

- **Language:** Python 3
- **PDF Parsing:** `pymupdf`
- **Embeddings:** `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Similarity Search:** `scikit-learn` (`cosine_similarity`)
- **LLM:** Google Gemini (`google-genai` SDK)
- **Environment:** Google Colab

---

## Getting Started

### Option 1: Run in Google Colab (Recommended)
1. Click the **Open in Colab** badge above.
2. Run the cells in order:
   - Install dependencies (`pymupdf`, `sentence-transformers`, `scikit-learn`, `google-genai`).
   - Upload your PDF file when prompted.
   - Enter your **Gemini API key** when prompted.
   - Start asking questions in the interactive chat loop (type `exit` to stop).

### Option 2: Run Locally
```bash
git clone https://github.com/UDAYNANNAKA/rag-.git
cd rag-
pip install pymupdf sentence-transformers scikit-learn google-genai jupyter
jupyter notebook rag.ipynb
```
> **Note:** `rag.ipynb` uses `google.colab.files.upload()` for file selection. If running locally, replace that cell with a local file path (e.g., `pdf_path = "your_document.pdf"`).

---

## Project Structure

```text
rag-/
├── rag.ipynb      # End-to-end RAG implementation notebook
└── README.md      # Project documentation
```
