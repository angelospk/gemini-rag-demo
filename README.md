# Gemini RAG Demo με Ελληνικά ΦΕΚ

Ένα RAG (Retrieval-Augmented Generation) σύστημα που απαντά ερωτήσεις βασισμένο σε PDF αρχεία (ΦΕΚ), χρησιμοποιώντας Gemini για embeddings και generation.

## Quick Start

### Τοπικά

```bash
# 1. Clone & install
git clone https://github.com/angelospk/gemini-rag-demo.git
cd gemini-rag-demo
pip install -r requirements.txt

# 2. Πρόσθεσε το API key (πάρε ένα από: https://makersuite.google.com/app/apikey)
echo "GOOGLE_API_KEY=your_key_here" > .env

# 3. Index τα PDFs
python src/ingest.py

# 4. Κάνε ερωτήσεις
python src/query.py
```

### Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/angelospk/gemini-rag-demo/blob/main/rag_demo.ipynb)

1. Κάνε κλικ στο badge παραπάνω
2. Τρέξε τα cells με τη σειρά
3. Βάλε το Gemini API key σου όταν ζητηθεί

## Project Structure

```
gemini-rag-demo/
├── pdfs/               # Τα PDF αρχεία (ΦΕΚ)
├── src/
│   ├── ingest.py       # PDF → FAISS ingestion με Gemini embeddings
│   └── query.py        # Interactive Q&A με Gemini
├── rag_demo.ipynb      # Notebook για Colab
├── requirements.txt    # Python dependencies
└── README.md
```

## Πώς Λειτουργεί

1. **Ingestion**: Τα PDFs διαβάζονται και χωρίζονται σε μικρά κομμάτια (chunks)
2. **Embeddings**: Κάθε chunk μετατρέπεται σε vector με **Gemini text-embedding-004** (υποστηρίζει ελληνικά!)
3. **Storage**: Τα vectors αποθηκεύονται στο FAISS (local vector database)
4. **Query**: Όταν κάνεις ερώτηση:
   - Βρίσκει τα πιο σχετικά chunks (similarity search)
   - Σε ερωτήσεις για «κάθε» ή «όλα τα ΦΕΚ», κρατά τουλάχιστον ένα σχετικό chunk από κάθε αρχείο
   - Τα στέλνει στο Gemini μαζί με την ερώτηση
   - Παίρνεις απάντηση βασισμένη στα έγγραφα

## Παράδειγμα

```
Ερώτηση: Ποιο είναι το θέμα κάθε ΦΕΚ;

Απάντηση:
Με βάση τα αποσπάσματα, τα θέματα κάθε ΦΕΚ είναι τα εξής:
1. Διαμόρφωση ακινήτου και συνεργασία φορέων
2. Νομικές διατάξεις για τη δημόσια διοίκηση
3. Ναυτιλιακές ρυθμίσεις για ελληνικά πληρώματα
4. Αρμοδιότητες και δράσεις Δήμου

Πηγές:
  - 20260200262.pdf (σελ. 4)
  - 20260200264.pdf (σελ. 2)
  - 20260200265.pdf (σελ. 2)
  - 20260200271.pdf (σελ. 3)
```

## Technologies

- **LangChain** - RAG framework (LCEL chains, document loaders, text splitters)
- **FAISS** - Vector database (local, by Meta AI)
- **Gemini text-embedding-004** - Embeddings (υποστηρίζει ελληνικά)
- **Gemini 2.5 Flash** - LLM for generation
- **PyPDF** - PDF parsing
