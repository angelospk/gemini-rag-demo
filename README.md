# RAG Demo με Ελληνικά ΦΕΚ

Ένα απλό Retrieval-Augmented Generation (RAG) σύστημα που απαντά ερωτήσεις βασισμένο σε PDF αρχεία (ΦΕΚ).

## Quick Start

### Τοπικά

```bash
# 1. Clone & install
git clone https://github.com/angelospk/langdemo.git
cd langdemo
pip install -r requirements.txt

# 2. Πρόσθεσε το API key (πάρε ένα από: https://makersuite.google.com/app/apikey)
echo "GOOGLE_API_KEY=your_key_here" > .env

# 3. Index τα PDFs
python src/ingest.py

# 4. Κάνε ερωτήσεις
python src/query.py
```

### Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/angelospk/langdemo/blob/main/rag_demo.ipynb)

1. Κάνε κλικ στο badge παραπάνω
2. Τρέξε τα cells με τη σειρά
3. Βάλε το Gemini API key σου όταν ζητηθεί

## 📁 Project Structure

```
langdemo/
├── pdfs/               # Τα PDF αρχεία (ΦΕΚ)
├── src/
│   ├── ingest.py       # Script για indexing PDFs → FAISS
│   └── query.py        # Script για ερωτήσεις
├── rag_demo.ipynb      # Notebook για Colab
├── requirements.txt    # Python dependencies
└── README.md
```

## 🔧 Πώς Λειτουργεί

1. **Ingestion**: Τα PDFs διαβάζονται και χωρίζονται σε μικρά κομμάτια (chunks)
2. **Embeddings**: Κάθε chunk μετατρέπεται σε vector με sentence-transformers
3. **Storage**: Τα vectors αποθηκεύονται στο FAISS (local vector database)
4. **Query**: Όταν κάνεις ερώτηση:
   - Βρίσκει τα πιο σχετικά chunks (similarity search)
   - Τα στέλνει στο Gemini μαζί με την ερώτηση
   - Παίρνεις απάντηση βασισμένη στα έγγραφα

## Παράδειγμα

```
Ερώτηση: Ποιες αποφάσεις αναφέρονται;

Απάντηση:
Στα έγγραφα αναφέρονται οι εξής αποφάσεις...

Πηγές:
  • 20260200262.pdf (σελ. 1)
  • 20260200264.pdf (σελ. 3)
```

## Technologies

- **FAISS** - Vector database (runs locally, by Facebook AI)
- **LangChain** - RAG framework
- **Sentence-Transformers** - Embeddings (all-MiniLM-L6-v2)
- **Gemini API** - LLM for generation (free tier)
- **PyPDF** - PDF parsing

