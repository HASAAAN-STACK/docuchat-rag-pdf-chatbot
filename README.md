# 📄 DocuChat: Chat with your PDFs (RAG)

A retrieval-augmented generation (RAG) chatbot that answers questions about your own PDF documents, with a page-level citation for every fact. When the answer isn't in your documents it says so instead of inventing one.

**Stack:** Python · OpenAI-compatible LLM API · ChromaDB vector store · Streamlit · pypdf

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/HASAAAN-STACK/docuchat-rag-pdf-chatbot/blob/main/notebooks/colab_demo.ipynb) **Try it with no API key:** the Colab notebook runs a local Ollama model (`qwen2.5:7b` + `nomic-embed-text`) on a free T4 GPU, indexes the *Attention Is All You Need* paper and answers questions with page citations.

## How it works

```
PDF ──► page text ──► overlapping chunks ──► embeddings ──► ChromaDB
                                                              │
Question ──► embedding ──► top-k similar chunks ◄─────────────┘
                                   │
                    grounded prompt with tagged excerpts
                                   │
                         LLM answer with [1][2] citations
```

1. **Ingest** (`rag/ingest.py`): extracts text page by page and splits it into ~900-character chunks with 150-character overlap, breaking on sentence boundaries. Each chunk keeps its file name and page number.
2. **Index**: chunks are embedded and upserted into a persistent ChromaDB collection (cosine similarity). Re-indexing the same file doesn't duplicate chunks.
3. **Retrieve** (`rag/pipeline.py`): the question is embedded and the top-k closest chunks are fetched.
4. **Generate**: the LLM receives only the tagged excerpts and a strict system prompt. It must cite sources, and must say "I couldn't find that" when the context doesn't contain the answer.
5. **Chat memory**: the last few turns are included, so follow-up questions work.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your API key
streamlit run app.py
```

Upload one or more PDFs in the sidebar, click **Index documents**, then ask questions.

To use another provider (Groq, Together, or a local model through Ollama), set `OPENAI_BASE_URL` and the model names in `.env`.

## Tests

```bash
pytest -q
```

## Possible extensions
- Hybrid search (BM25 + vectors) and a reranker
- Evaluation with a question/answer test set (faithfulness, answer relevance)
- FastAPI backend and Docker image for deployment
- Support for DOCX, web pages and scanned PDFs (OCR)
