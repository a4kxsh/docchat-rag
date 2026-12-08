# DocChat AI — PDF Question-Answering System (RAG)

A lightweight **Retrieval-Augmented Generation (RAG)** web application that lets users upload any PDF document and ask natural-language questions, returning grounded answers with exact page citations.

## Architecture
1. **PDF Ingestion & Chunking (`pypdf`):** Extracts text page-by-page and splits it into overlapping 600-character chunks (100-character overlap) with page metadata.
2. **Local Embeddings (`sentence-transformers`):** Encodes chunks using `all-MiniLM-L6-v2` on CPU.
3. **Vector Search (`FAISS`):** Indexes normalized vectors using `IndexFlatIP` for fast cosine-similarity retrieval of the top-K relevant chunks.
4. **Grounded Generation (`Google Gemini API`):** Sends retrieved context + query to `gemini-3.5-flash-lite` with strict citation instructions to minimize hallucinations.

## Tech Stack
- **Python**, **Streamlit**
- **FAISS** (`faiss-cpu`), **Sentence-Transformers**
- **Google Gemini API** (`google-genai`), **PyPDF**

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Enter your free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) in the sidebar, upload a PDF, and start chatting.
