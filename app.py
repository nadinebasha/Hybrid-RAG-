
import gradio as gr

from utils import load_documents
from bm25_retrieval import BM25Retriever
from semantic_search import SemanticRetriever
from hybrid_search import HybridRetriever
from rag import generate_answer

print("Loading documents...")
documents = load_documents("data")

print("Building BM25...")
bm25 = BM25Retriever(documents)

print("Building Semantic Search...")
semantic = SemanticRetriever(documents)

print("Building Hybrid Search...")
hybrid = HybridRetriever(bm25, semantic)

def ask_question(query):
    retrieved = hybrid.search(query, top_k=3)

    answer = generate_answer(query, retrieved)

    sources = "\n\n".join([
        f"[{i+1}] {doc['title']}\nRetrieved via Hybrid Search"
        for i, doc in enumerate(retrieved)
    ])

    return answer, sources

demo = gr.Interface(
    fn=ask_question,
    inputs=gr.Textbox(
        lines=2,
        placeholder="Ask a technical question..."
    ),
    outputs=[
        gr.Textbox(label="Answer"),
        gr.Textbox(label="Sources")
    ],
    title="Hybrid RAG QA Assistant",
    description="BM25 + Semantic Search + RAG"
)

demo.launch()
