"""
Ingest PDFs into FAISS vector store.
Reads all PDFs from pdfs/ folder and creates embeddings using Gemini.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Fix OpenMP conflict
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# Load environment variables
load_dotenv()

# Paths
PDF_DIR = Path(__file__).parent.parent / "pdfs"
FAISS_DIR = Path(__file__).parent.parent / "faiss_index"


def load_pdfs(pdf_dir: Path) -> list:
    """Load all PDFs from directory."""
    documents = []
    pdf_files = list(pdf_dir.glob("*.pdf"))
    
    print(f"Βρέθηκαν {len(pdf_files)} PDF αρχεία")
    
    for pdf_path in pdf_files:
        print(f"  Φόρτωση: {pdf_path.name}")
        loader = PyPDFLoader(str(pdf_path))
        docs = loader.load()
        
        # Add source filename to metadata
        for doc in docs:
            doc.metadata["source_file"] = pdf_path.name
        
        documents.extend(docs)
    
    print(f"Φορτώθηκαν {len(documents)} σελίδες συνολικά")
    return documents


def split_documents(documents: list) -> list:
    """Split documents into chunks for better retrieval."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Δημιουργήθηκαν {len(chunks)} chunks")
    return chunks


def create_vectorstore(chunks: list, persist_dir: Path):
    """Create FAISS vector store with Gemini embeddings."""
    print("Δημιουργία embeddings με Gemini (μπορεί να πάρει λίγο)...")
    
    # Use Gemini embeddings (supports Greek!)
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004"
    )
    
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings,
    )
    
    persist_dir.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(persist_dir))
    
    print(f"Αποθηκεύτηκε στο: {persist_dir}")
    return vectorstore


def main():
    """Main ingestion pipeline."""
    print("=" * 50)
    print("RAG Ingestion για ΦΕΚ")
    print("=" * 50)
    
    if not PDF_DIR.exists() or not list(PDF_DIR.glob("*.pdf")):
        print(f"Δεν βρέθηκαν PDFs στο: {PDF_DIR}")
        return
    
    documents = load_pdfs(PDF_DIR)
    chunks = split_documents(documents)
    create_vectorstore(chunks, FAISS_DIR)
    
    print("=" * 50)
    print("Ολοκληρώθηκε! Τώρα μπορείς να κάνεις ερωτήσεις με:")
    print("   python src/query.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
