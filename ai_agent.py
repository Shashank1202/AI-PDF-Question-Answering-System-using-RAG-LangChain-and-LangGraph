import os
os.environ["GROQ_API_KEY"] = "API_KEY"

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from groq import Groq
from langgraph.graph import StateGraph, END
from typing import TypedDict, List

# Load & split PDF
loader = PyPDFLoader("pdf file")
docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# Embeddings + Vector DB
emb = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
db = FAISS.from_documents(chunks, emb)
retriever = db.as_retriever()


client = Groq()

# LangGraph state
class RAGState(TypedDict):
    question: str
    docs: List[str]
    answer: str

def retrieve(state: RAGState):
    state["docs"] = retriever.invoke(state["question"])
    return state

def generate(state: RAGState):
    context = "\n".join([d.page_content for d in state["docs"]])
    
    prompt = f"Context:\n{context}\n\nQuestion: {state['question']}\nAnswer:"

    res = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}]
    )

    state["answer"] = res.choices[0].message.content
    return state

# Building graph
graph = StateGraph(RAGState)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)

graph.set_entry_point("retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", END)

app = graph.compile()

result = app.invoke({"question": "What are the programming languages he knows"})
print(result["answer"])
