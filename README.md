# DocChat AI — PDF Question-Answering System (RAG)

A clean, mobile-friendly **Retrieval-Augmented Generation (RAG)** web application that lets users upload any PDF document and ask natural-language questions, returning grounded answers with exact page citations.

## Live Demo
- **Web App:** [https://docchat-rag-ak.streamlit.app/](https://docchat-rag-ak.streamlit.app/)

## Features
- **One-Click Document Insights:** Instant *Simple Summary*, *Key Takeaways*, and *Suggested Questions* for any uploaded PDF.
- **Grounded Q&A with Citations:** Answers strictly from retrieved document sections and shows exact page numbers & similarity scores.
- **Whole-Document Summary Sampling:** Samples evenly across the entire PDF for accurate summaries on long reports.
- **Resilient Model Fallback:** Automatically retries and falls back across Gemini models (`gemini-3.5-flash-lite`, `gemini-2.5-flash-lite`, `gemini-2.0-flash`, `gemini-flash-latest`) during traffic spikes.
- **Chat Export:** Download Q&A notes as a `.txt` file anytime.

## Architecture
1. **PDF Ingestion & Chunking (`pypdf`):** Extracts text page-by-page and splits it into overlapping 700-character chunks (120-character overlap) with page metadata.
2. **Local Embeddings (`sentence-transformers`):** Encodes chunks using `all-MiniLM-L6-v2` on CPU.
3. **Vector Search (`FAISS`):** Indexes normalized vectors using `IndexFlatIP` for fast cosine-similarity retrieval of the top-K relevant chunks.
4. **Grounded Generation (`Google Gemini API`):** Sends retrieved context + query to Gemini with strict citation instructions to minimize hallucinations.

## Tech Stack
- **Python**, **Streamlit**
- **FAISS** (`faiss-cpu`), **Sentence-Transformers**
- **Google Gemini API** (`google-genai`), **PyPDF**

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
Enter your free Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) in the sidebar (saved locally in `.env`), upload a PDF, and start chatting.
