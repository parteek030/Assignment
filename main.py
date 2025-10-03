from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from typing import List
import os
from langchain_groq import ChatGroq
import query_processing  # your module with Preprocessing, EmbeddingManager, VectorStore, RAGRetriever, RAG

app = FastAPI()

# --- Serve frontend ---
app.mount("/static", StaticFiles(directory="."), name="static")

@app.get("/", response_class=HTMLResponse)
def serve_frontend():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

# --- Upload folder ---
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# --- Global objects for processed PDFs ---
embedding_manager = None
vectorstore = None
processed_documents = []

# --- Step 1: Upload PDFs ---
@app.post("/upload-multiple")
async def upload_multiple(files: List[UploadFile] = File(...)):
    global embedding_manager, vectorstore, processed_documents

    processed_documents = []  # reset
    uploaded_files = []

    # Save uploaded PDFs
    for file in files:
        file_path = os.path.join(UPLOAD_FOLDER, file.filename)
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        uploaded_files.append({"filename": file.filename, "path": file_path})

    # Process all PDFs at once
    documents = query_processing.Preprocessing.process_all_pdfs(UPLOAD_FOLDER)
    chunks = query_processing.Preprocessing.split_documents(documents)

    # Initialize embedding manager and vector store
    embedding_manager = query_processing.EmbeddingManager()
    vectorstore = query_processing.VectorStore()

    texts = [doc.page_content for doc in chunks]
    embeddings = embedding_manager.generate_embeddings(texts)
    vectorstore.add_documents(chunks, embeddings)

    processed_documents = documents  # store for reference

    return {
        "message": "Files uploaded and processed successfully",
        "files": [f["filename"] for f in uploaded_files]
    }

# --- Step 2: Query endpoint ---
class Query(BaseModel):
    text: str

@app.post("/query")
def query_rag(query: Query):
    global embedding_manager, vectorstore
    if not embedding_manager or not vectorstore:
        return {"error": "No PDFs uploaded yet."}

    rag_retriever = query_processing.RAGRetriever(vectorstore, embedding_manager)

    groq_api_key = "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"
    llm = ChatGroq(
        groq_api_key=groq_api_key,
        model_name="gemma2-9b-it",
        temperature=0.1,
        max_tokens=1024
    )

    result = query_processing.RAG.rag_advanced(
        query.text,
        rag_retriever,
        llm,
        top_k=1,
        min_score=0.1,
        return_context=True
    )

    return {
        "Answer": result['answer'],
        "Sources": result['sources'],
        "Confidence": result['confidence'],
        # "Context Preview": result['context'][:300]
    }
