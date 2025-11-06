# SmartChat – RAG over your PDFs (Streamlit + LangChain + OpenAI)

This is a minimal, production-ready starter to build a personal AI assistant that
can answer questions about your uploaded PDF(s) using Retrieval-Augmented Generation (RAG).

## Features
- Upload one or more PDFs
- Chunk + embed with `OpenAIEmbeddings`
- Vector search via FAISS
- Prompted answer with citations (source snippets)
- Clean Streamlit UI
- Session-based cache so you don't re-embed unless files change

## Quickstart

1) **Clone / unzip** this folder.
2) Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```
3) **Install deps:**
   ```bash
   pip install -r requirements.txt
   ```
4) **Set your OpenAI key:**
   - Copy `.env.example` to `.env` and paste your `OPENAI_API_KEY`
   ```bash
   cp .env.example .env   # Windows: copy .env.example .env
   ```
5) **Run the app:**
   ```bash
   streamlit run app.py
   ```

## Notes
- By default this uses `gpt-4o-mini` for answers and `text-embedding-3-small` for embeddings.
  You can tweak these in `app.py`.
- If you don't want to re-embed PDFs each run, keep the app open or persist the FAISS index to disk.

## Deploy (Streamlit Community Cloud)
- Push this repo to GitHub.
- On Streamlit Cloud, set `OPENAI_API_KEY` as a secret.
- Add the same Python version as your local if needed.
