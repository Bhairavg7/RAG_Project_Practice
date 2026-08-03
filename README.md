# Lumina RAG Studio

A production-style local Retrieval-Augmented Generation (RAG) application built in Python. It allows you to upload PDF and text documents, split them into searchable chunks, embed them using a local sentence-transformer model, retrieve the most relevant passages from a persistent vector store, and generate grounded answers using Groq's free LLM API.

## What the app does

- Ingests local files and uploaded documents
- Extracts text from PDFs and text files
- Splits content into chunks for retrieval
- Stores embeddings in a persistent ChromaDB vector store
- Retrieves the most relevant passages by cosine similarity
- Generates a grounded, cited answer using an LLM via the free Groq API
- Presents the experience through a polished Streamlit UI

## Tech stack

- Python 3.10+
- Streamlit for the interface
- ChromaDB for vector storage
- SentenceTransformers for local embeddings
- Groq API (Llama 3.3 70B) for answer generation
- LangChain document loaders and text splitters
- PDF/text processing using PyMuPDF and standard text loaders

## Project structure

- [main.py](main.py) - Streamlit application entry point
- [requirements.txt](requirements.txt) - Python package dependencies
- [pyproject.toml](pyproject.toml) - project metadata and dependency metadata
- [data/](data/) - local documents and persistent vector store
- [notebook/](notebook/) - experimental notebooks and exploration files

## Setup

1. Open a terminal in the project root.
2. Activate the project virtual environment:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

3. Install dependencies:

   ```powershell
   pip install -r requirements.txt
   ```

4. Optional: install the project as editable:

   ```powershell
   pip install -e .
   ```

5. Configure your free Groq API key:

   ```powershell
   Copy-Item .env.example .env
   ```

   Then edit `.env` and set `GROQ_API_KEY=...` with a free key from
   https://console.groq.com/keys (no credit card required). Optionally set
   `GROQ_MODEL` to override the default model (`llama-3.3-70b-versatile`).

## Run the application

Start the Streamlit app from the project root:

```powershell
streamlit run main.py
```

The app will launch in your browser and allow you to:

- upload documents
- build the vector index
- ask questions over the stored content
- review source excerpts and relevance

## Data sources

The app automatically looks for content in:

- [data/text_files/](data/text_files/)
- [data/PDFs/](data/PDFs/)

It also supports uploaded files from the UI.

## Notes

This is a practical local RAG starter that is suitable for demos, internal knowledge bases, and enterprise document Q&A workflows. Embeddings and retrieval run entirely locally; only the final answer-generation step calls the Groq API. It can be extended with:

- document metadata filters
- conversation memory and chat history
- authentication and multi-user access
- streaming responses from the LLM
- deployment to Azure App Service or Container Apps

## Example usage

1. Upload a PDF or text file
2. Click Build / Refresh Index
3. Ask a question such as:
   "What are the key ideas in this document?"
4. Review the answer and the top relevant source passages
