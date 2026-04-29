import streamlit as st
from typing import TypedDict, List
from dotenv import load_dotenv
load_dotenv()
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document

from langchain_groq import ChatGroq
from langgraph.graph import StateGraph, END

st.set_page_config(page_title="RAG Support Bot", layout="wide")

import os
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

@st.cache_resource
def setup_system():
    loader = PyPDFLoader("sample1.pdf")
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=120
    )
    chunks = splitter.split_documents(documents)

    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    db = Chroma.from_documents(chunks, embeddings)

    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model_name="llama-3.1-8b-instant"
    )

    return db, llm

db, llm = setup_system()


class State(TypedDict):
    query: str
    context: List[Document]
    answer: str
    confidence: float
    escalate: bool
    reasoning: str

def retrieve_node(state: State):
    docs = db.similarity_search(state["query"], k=6)
    return {"context": docs}

def generate_node(state: State):
    context_text = "\n\n".join([doc.page_content for doc in state["context"]])

    prompt = f"""
You are a customer support assistant.

Rules:
- Answer ONLY using context
- If not found → say "NOT FOUND"

Context:
{context_text}

Question:
{state['query']}

Answer:
"""

    response = llm.invoke(prompt)
    answer = response.content.strip()

    if len(state["context"]) == 0:
        confidence = 0.2
    elif "NOT FOUND" in answer.upper():
        confidence = 0.4
    else:
        confidence = 0.85

    return {"answer": answer, "confidence": confidence}

def reasoning_node(state: State):
    if state["confidence"] < 0.5:
        return {"reasoning": "Low confidence or missing context"}
    return {"reasoning": "Relevant context found"}

def route_node(state: State):
    return {"escalate": state["confidence"] < 0.5}

def output_node(state: State):
    if state["escalate"]:
        return {"answer": "⚠️ Escalated to Human Support"}
    return {"answer": state["answer"]}

graph = StateGraph(State)

graph.add_node("retrieve", retrieve_node)
graph.add_node("generate", generate_node)
graph.add_node("reason", reasoning_node)
graph.add_node("route", route_node)
graph.add_node("output", output_node)

graph.set_entry_point("retrieve")

graph.add_edge("retrieve", "generate")
graph.add_edge("generate", "reason")
graph.add_edge("reason", "route")
graph.add_edge("route", "output")
graph.add_edge("output", END)

app = graph.compile()

st.title("🤖 Customer Support Assistant (RAG + LangGraph)")

query = st.text_input("Ask your question:")

if st.button("Submit") and query:
    with st.spinner("Processing..."):
        result = app.invoke({
            "query": query,
            "context": [],
            "answer": "",
            "confidence": 0.0,
            "escalate": False,
            "reasoning": ""
        })

        st.subheader("💬 Answer")
        st.write(result["answer"])

        st.subheader("📊 Confidence")
        st.write(result["confidence"])

        st.subheader("🧠 Reasoning")
        st.write(result["reasoning"])