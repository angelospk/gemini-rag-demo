"""
Query the RAG system.
Uses FAISS for retrieval and Gemini for generation.
"""

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Fix OpenMP conflict
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough

try:
    from .retrieval import retrieve_documents
except ImportError:  # Running the file directly from the repository root.
    from retrieval import retrieve_documents

# Load environment variables
load_dotenv()

# Paths
FAISS_DIR = Path(__file__).parent.parent / "faiss_index"

# System prompt
SYSTEM_PROMPT = """Είσαι ένας βοηθός που απαντά ερωτήσεις βασισμένες σε επίσημα έγγραφα (ΦΕΚ).
Χρησιμοποίησε ΜΟΝΟ τις πληροφορίες από τα παρακάτω αποσπάσματα για να απαντήσεις.
Αν δεν βρίσκεις την απάντηση στα αποσπάσματα, πες ότι δεν έχεις αρκετές πληροφορίες.

Αποσπάσματα από ΦΕΚ:
{context}"""


def load_vectorstore() -> FAISS:
    """Load existing FAISS vector store."""
    if not FAISS_DIR.exists():
        raise FileNotFoundError(
            f"Δεν βρέθηκε η βάση δεδομένων στο {FAISS_DIR}\n"
            "   Τρέξε πρώτα: python src/ingest.py"
        )
    
    # Use same Gemini embeddings as ingestion
    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/text-embedding-004"
    )
    
    vectorstore = FAISS.load_local(
        str(FAISS_DIR),
        embeddings,
        allow_dangerous_deserialization=True
    )
    
    return vectorstore


def format_docs(docs):
    """Format retrieved documents into a single string."""
    formatted = []
    for doc in docs:
        source = doc.metadata.get("source_file", "Άγνωστο")
        page = doc.metadata.get("page", "?")
        page_num = page + 1 if isinstance(page, int) else page
        formatted.append(f"[{source}, σελ. {page_num}]\n{doc.page_content}")
    return "\n\n".join(formatted)


def create_rag_chain(vectorstore: FAISS):
    """Create RAG chain using LCEL."""
    
    api_key = os.getenv("GOOGLE_API_KEY")
    if not api_key:
        raise ValueError(
            "Δεν βρέθηκε GOOGLE_API_KEY!\n"
            "   Πρόσθεσέ το στο .env αρχείο ή σαν environment variable."
        )
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=api_key,
        temperature=0.3,
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ])
    
    retriever = RunnableLambda(lambda question: retrieve_documents(vectorstore, question))
    
    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    
    return chain, retriever


def main():
    """Interactive query loop."""
    print("=" * 50)
    print("RAG Query για ΦΕΚ")
    print("=" * 50)
    print("Γράψε 'exit' για έξοδο\n")
    
    print("Φόρτωση βάσης δεδομένων...")
    vectorstore = load_vectorstore()
    
    print("Σύνδεση με Gemini...")
    chain, retriever = create_rag_chain(vectorstore)
    print("Έτοιμο!\n")
    
    while True:
        question = input("Ερώτηση: ").strip()
        
        if question.lower() in ["exit", "quit", "q", "έξοδος"]:
            print("Αντίο!")
            break
        
        if not question:
            continue
        
        print("\nΑναζήτηση και δημιουργία απάντησης...\n")
        
        try:
            answer = chain.invoke(question)
            source_docs = retriever.invoke(question)
            
            print("Απάντηση:")
            print("-" * 40)
            print(answer)
            print("-" * 40)
            
            print("\nΠηγές:")
            sources = set()
            for doc in source_docs:
                source_file = doc.metadata.get("source_file", "Άγνωστο")
                page = doc.metadata.get("page", "?")
                page_num = page + 1 if isinstance(page, int) else page
                sources.add(f"  - {source_file} (σελ. {page_num})")
            print("\n".join(sorted(sources)))
            print()
            
        except Exception as e:
            print(f"Σφάλμα: {e}\n")


if __name__ == "__main__":
    main()
