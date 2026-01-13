import os
import pdfplumber
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
import google.generativeai as genai
from typing import List, Dict, Any, Optional
import hashlib
from dotenv import load_dotenv
from flask import Flask, request, jsonify
import tempfile
import shutil
from datetime import datetime

# Load environment variables
load_dotenv()

# Initialize Flask app
app = Flask(__name__)

# API Key for authentication (set in .env)
API_KEY = os.getenv("API_KEY")

class PDFRAGSystem:
    def __init__(self, db_path: str = "./chroma_db"):
        self.db_path = db_path
        print("Loading embedding model...")
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Initializing vector database...")
        self.chroma_client = chromadb.PersistentClient(
            path=self.db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        print("Initializing Gemini LLM...")
        genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
        self.llm = genai.GenerativeModel('gemini-2.5-flash')
        self.collection_name = "pdf_documents"
        self.collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
        print("RAG system initialized successfully!")

    def extract_text_from_pdf(self, pdf_path: str) -> Dict[str, Any]:
        full_text = ""
        page_texts = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                total_pages = len(pdf.pages)
                for i, page in enumerate(pdf.pages):
                    text = page.extract_text()
                    if text:
                        full_text += text + "\n\n"
                        page_texts.append({
                            "page_number": i + 1,
                            "text": text[:500] + "..." if len(text) > 500 else text,
                            "char_count": len(text)
                        })
                return {
                    "full_text": full_text,
                    "page_count": total_pages,
                    "page_extracts": page_texts
                }
        except Exception as e:
            raise ValueError(f"Error extracting text: {e}")

    def ingest_directory(self, directory_path: str):
        results = []
        for filename in os.listdir(directory_path):
            if filename.lower().endswith(".pdf"):
                pdf_path = os.path.join(directory_path, filename)
                try:
                    result = self.process_pdf(pdf_path)
                    results.append({
                        "file": filename,
                        "status": "success",
                        "chunks": result["total_chunks"]
                    })
                except Exception as e:
                    results.append({
                        "file": filename,
                        "status": "failed",
                        "error": str(e)
                    })
        return results


    def chunk_text(self, text: str, source: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
        chunks = text_splitter.split_text(text)
        documents = []
        for i, chunk in enumerate(chunks):
            metadata = {
                "source": source,
                "chunk_id": i,
                "total_chunks": len(chunks),
                "document_id": hashlib.md5(source.encode()).hexdigest()[:16]
            }
            doc = Document(page_content=chunk, metadata=metadata)
            documents.append(doc)
        return documents

    def generate_embeddings(self, texts: List[str]) -> List[List[float]]:
        embeddings = self.embedding_model.encode(texts, show_progress_bar=False)
        return embeddings.tolist()

    def store_in_vector_db(self, documents: List[Document], collection_name: Optional[str] = None):
        collection = self.collection
        if collection_name:
            collection = self.chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        texts = [doc.page_content for doc in documents]
        metadatas = [doc.metadata for doc in documents]
        ids = [self._generate_id(text, metadata) for text, metadata in zip(texts, metadatas)]
        embeddings = self.generate_embeddings(texts)
        collection.add(embeddings=embeddings, documents=texts, metadatas=metadatas, ids=ids)
        return len(documents)

    def _generate_id(self, text: str, metadata: Dict) -> str:
        content = text + str(metadata)
        return hashlib.md5(content.encode()).hexdigest()

    def process_pdf(self, pdf_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> Dict[str, Any]:
        extraction_result = self.extract_text_from_pdf(pdf_path)
        documents = self.chunk_text(
            extraction_result["full_text"], source=pdf_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )
        chunks_stored = self.store_in_vector_db(documents)
        return {
            "success": True,
            "total_pages": extraction_result["page_count"],
            "total_chunks": chunks_stored,
            "document_id": hashlib.md5(pdf_path.encode()).hexdigest()[:16],
            "characters_processed": len(extraction_result["full_text"])
        }

    def retrieve_relevant_chunks(self, query: str, k: int = 5, collection_name: Optional[str] = None) -> List[Dict[str, Any]]:
        collection = self.collection
        if collection_name:
            collection = self.chroma_client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"}
            )
        query_embedding = self.embedding_model.encode([query]).tolist()[0]
        results = collection.query(
            query_embeddings=[query_embedding], n_results=k, include=["documents", "metadatas", "distances"]
        )
        retrieved_chunks = []
        if results['documents'] and results['documents'][0]:
            for i in range(len(results['documents'][0])):
                chunk = {
                    'text': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'similarity_score': 1 - results['distances'][0][i]
                }
                retrieved_chunks.append(chunk)
        return retrieved_chunks

    def generate_answer(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        if not retrieved_chunks:
            return "I couldn't find any relevant information in the documents to answer your question."
        context = "\n\n---\n\n".join([chunk['text'] for chunk in retrieved_chunks])
        prompt = f"""I'll share some document excerpts and ask a question. Please give me a concise, human-like answer.

Ground rules:
- Answer naturally, like you're explaining to a colleague
- Be brief but precise - aim for 2-4 sentences maximum
- Use information from the excerpts below or what you know
- If you see specific references (like Article 10, Section 5), mention them briefly
- No bullet points unless absolutely necessary

Excerpts:
{context}

Question: {query}

Answer (concise and natural):"""
        try:
            response = self.llm.generate_content(prompt)
            return response.text
        except Exception as e:
            return "I apologize, but I ran into an issue while preparing your answer."

    def query(self, question: str, k: int = 5, include_sources: bool = True) -> Dict[str, Any]:
        import time
        start_time = time.time()
        greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]
        if question.lower() in greetings:
            return {
                'question': question,
                'answer': "Hello! I'm ready to help you explore the document. What would you like to know about?",
                'sources': [],
                'retrieved_chunks_count': 0,
                'processing_time_ms': int((time.time() - start_time) * 1000)
            }
        if "thank" in question.lower():
            return {
                'question': question,
                'answer': "You're welcome! Is there anything else you'd like to know about the document?",
                'sources': [],
                'retrieved_chunks_count': 0,
                'processing_time_ms': int((time.time() - start_time) * 1000)
            }
        if "how are you" in question.lower():
            return {
                'question': question,
                'answer': "I'm doing well, thanks for asking! Ready to help you with any questions about the document.",
                'sources': [],
                'retrieved_chunks_count': 0,
                'processing_time_ms': int((time.time() - start_time) * 1000)
            }
        retrieved_chunks = self.retrieve_relevant_chunks(question, k)
        answer = self.generate_answer(question, retrieved_chunks)
        response = {
            'question': question,
            'answer': answer,
            'retrieved_chunks_count': len(retrieved_chunks),
            'processing_time_ms': int((time.time() - start_time) * 1000)
        }
        if include_sources:
            response['sources'] = [
                {
                    'content': chunk['text'][:300] + "..." if len(chunk['text']) > 300 else chunk['text'],
                    'metadata': chunk['metadata'],
                    'similarity_score': round(chunk['similarity_score'], 3)
                }
                for chunk in retrieved_chunks
            ]
        else:
            response['sources'] = []
        return response

    def get_collection_info(self) -> Dict[str, Any]:
        try:
            count = self.collection.count()
            return {"collection_name": self.collection_name, "document_count": count, "status": "active"}
        except:
            return {"status": "no_collection"}

    def clear_database(self):
        try:
            self.chroma_client.delete_collection(self.collection_name)
            return True
        except:
            return False

# Initialize RAG system
rag_system = PDFRAGSystem(db_path="./chroma_db")

# Helper to check API key
def require_api_key():
    key = request.headers.get('X-API-Key')
    if not key or key != API_KEY:
        return jsonify({"error": "Unauthorized"}), 401
    return None

@app.route("/", methods=["GET"])
def root():
    return jsonify({
        "message": "PDF RAG API Server",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "query": "/query (POST)",
            "upload": "/upload (POST)",
            "info": "/info",
            "clear": "/clear (POST)"
        }
    })

@app.route("/health", methods=["GET"])
def health_check():
    collection_info = rag_system.get_collection_info()
    return jsonify({
        "status": "healthy",
        "vector_db_documents": collection_info.get("document_count", 0),
        "model_loaded": True,
        "timestamp": datetime.now().isoformat()
    })

@app.route("/query", methods=["POST"])
def query_document():
    # auth_error = require_api_key()
    # if auth_error:
    #     return auth_error
    try:
        data = request.get_json()
        if not data or "question" not in data:
            return jsonify({"error": "Missing 'question' in request"}), 400
        question = data["question"]
        k = data.get("k", 5)
        include_sources = data.get("include_sources", True)
        result = rag_system.query(question=question, k=k, include_sources=include_sources)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": f"Query failed: {str(e)}"}), 500

@app.route("/upload", methods=["POST"])
def upload_pdf():
    auth_error = require_api_key()
    if auth_error:
        return auth_error
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["file"]
    if not file.filename.endswith('.pdf'):
        return jsonify({"error": "Only PDF files are allowed"}), 400
    chunk_size = int(request.form.get("chunk_size", 1000))
    chunk_overlap = int(request.form.get("chunk_overlap", 200))
    temp_dir = tempfile.mkdtemp()
    temp_path = os.path.join(temp_dir, file.filename)
    try:
        file.save(temp_path)
        result = rag_system.process_pdf(pdf_path=temp_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        return jsonify({
            "message": "PDF processed successfully",
            "document_id": result["document_id"],
            "total_chunks": result["total_chunks"],
            "total_pages": result["total_pages"]
        })
    except Exception as e:
        return jsonify({"error": f"PDF processing failed: {str(e)}"}), 500
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

@app.route("/info", methods=["GET"])
def get_document_info():
    auth_error = require_api_key()
    if auth_error:
        return auth_error
    try:
        info = rag_system.get_collection_info()
        return jsonify(info)
    except Exception as e:
        return jsonify({"error": f"Failed to get info: {str(e)}"}), 500

@app.route("/clear", methods=["POST"])
def clear_documents():
    auth_error = require_api_key()
    if auth_error:
        return auth_error
    try:
        success = rag_system.clear_database()
        if success:
            return jsonify({"message": "All documents cleared successfully"})
        else:
            return jsonify({"error": "Failed to clear documents"}), 500
    except Exception as e:
        return jsonify({"error": f"Failed to clear: {str(e)}"}), 500

if __name__ == "__main__":
    # docs_path = r"Documentsaa"
    # ingestion_results = rag_system.ingest_directory(docs_path)
    # print("Ingestion results:", ingestion_results)

    app.run(host="0.0.0.0", port=10000, debug=True)