

## Fichiers
- `retriever.py` : module réutilisable (`Retriever.retrieve(question, k, filters)`), backends ChromaDB et FAISS.
- `evaluate.py` : calcule Hit@K, Recall@K, Precision@K, MRR pour plusieurs K et génère le rapport `.md`.
- `test_set.json` : jeu de questions + sources attendues (à remplir avec 20–30 vraies questions).



## Installation
    pip install chromadb sentence-transformers numpy   # + faiss-cpu si FAISS

## Utilisation
    python retriever.py "Quel est le délai de préavis ?" -k 5 --db ./chroma_db --collection legal_chunks
    python evaluate.py --test-set test_set.json --ks 1 3 5 10 --out retrieval_report

#لى », « الخامسة »…) ou « 16 المكرر ثلاث مرات ».

