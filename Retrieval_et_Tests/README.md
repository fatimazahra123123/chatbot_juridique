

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
- 11 textes sont dupliqués (30 chunks, souvent entre member_1 et member_5) : ils créent des résultats redondants dans le top-K.
- 48 chunks font moins de 80 caractères.
- Un test de self-retrieval (chaque vecteur interrogé contre sa propre base) retrouve le bon chunk en top-1 dans 201 cas sur 204 ; les 3 échecs viennent des doublons.
