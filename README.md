
# Hybrid RAG Question Answering System

## Features
- BM25 lexical retrieval
- Semantic search using MiniLM embeddings
- Hybrid retrieval using Reciprocal Rank Fusion (RRF)
- RAG generation with OpenAI GPT
- Gradio UI
- Retrieval evaluation (MAP@10, MRR@10, nDCG@10)

## Installation

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

## Dataset
Place:
- top_ai_questions.json
- top_datascience_questions.json

inside the `data/` folder
```
