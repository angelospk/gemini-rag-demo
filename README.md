# Gemini RAG Demo με Ελληνικά ΦΕΚ

Τοπικό RAG (Retrieval-Augmented Generation) demo που απαντά ερωτήσεις πάνω σε ελληνικά PDF αρχεία ΦΕΚ, χρησιμοποιώντας FAISS για αναζήτηση και Gemini για embeddings και απαντήσεις.

## Quick Start

### Τοπικά

```bash
git clone https://github.com/angelospk/gemini-rag-demo.git
cd gemini-rag-demo
pip install -r requirements.txt

# Πρόσθεσε το Gemini API key (https://aistudio.google.com/app/apikey)
echo "GOOGLE_API_KEY=your_key_here" > .env

# Δημιουργία FAISS index από τα PDFs στο pdfs/
python src/ingest.py

# Διαδραστικές ερωτήσεις
python src/query.py
```

### Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/angelospk/gemini-rag-demo/blob/main/rag_demo.ipynb)

Άνοιξε το notebook, τρέξε τα cells με τη σειρά και δώσε το Gemini API key σου όταν ζητηθεί.

## Δομή

```
gemini-rag-demo/
├── pdfs/               # PDF αρχεία (ΦΕΚ)
├── src/
│   ├── ingest.py       # PDF -> chunks -> Gemini embeddings -> FAISS index
│   ├── retrieval.py    # Similarity search + per-document coverage σε γενικές ερωτήσεις
│   └── query.py        # Interactive Q&A CLI με Gemini
├── tests/              # Unit tests για retrieval
├── rag_demo.ipynb      # Notebook για Google Colab
├── requirements.txt
└── README.md
```

## Πώς λειτουργεί

1. **Ingestion (`src/ingest.py`)**: Διαβάζει τα PDFs με PyPDF, τα χωρίζει σε chunks (1000 χαρακτήρες, 200 overlap) και φτιάχνει vectors με `models/text-embedding-004`.
2. **Αποθήκευση**: Αποθηκεύει το index τοπικά στο `faiss_index/` με FAISS.
3. **Αναζήτηση & απάντηση (`src/retrieval.py`, `src/query.py`)**:
   - Κάνει similarity search για τα πιο σχετικά αποσπάσματα.
   - Σε ερωτήσεις για «κάθε» ή «όλα τα ΦΕΚ», εξασφαλίζει τουλάχιστον ένα σχετικό chunk από κάθε αρχείο.
   - Στέλνει τα αποσπάσματα στο `gemini-2.5-flash` και επιστρέφει απάντηση με παραπομπές σε αρχείο και σελίδα.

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

## Stack

- **LangChain** (LCEL chains, document loaders, text splitters)
- **FAISS** (local vector store)
- **Gemini `text-embedding-004`** (embeddings)
- **Gemini `2.5 Flash`** (generation)
- **PyPDF** (PDF parsing)
