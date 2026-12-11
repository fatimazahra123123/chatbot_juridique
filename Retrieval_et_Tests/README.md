# Groupe 3 – Retrieval et tests (Personne 6)

## Fichiers
- `retriever.py` : module réutilisable (`Retriever.retrieve(question, k, filters)`), backends ChromaDB et FAISS.
- `evaluate.py` : calcule Hit@K, Recall@K, Precision@K, MRR pour plusieurs K et génère le rapport `.md`.
- `test_set.json` : jeu de questions + sources attendues (à remplir avec 20–30 vraies questions).

## À demander au Groupe 2 (handover)
1. Chemin de la base + nom de collection (ou fichier `.faiss` + `chunks.jsonl`).
2. Nom exact du modèle d'embedding + préfixes (`query:` pour e5) + normalisation.
3. Métrique de similarité (cosine / l2 / ip).
4. Noms exacts des champs de métadonnées → adapter `METADATA_KEYS` dans `retriever.py`.

## Installation
    pip install chromadb sentence-transformers numpy   # + faiss-cpu si FAISS

## Utilisation
    python retriever.py "Quel est le délai de préavis ?" -k 5 --db ./chroma_db --collection legal_chunks
    python evaluate.py --test-set test_set.json --ks 1 3 5 10 --out retrieval_report

## Plan de travail conseillé
1. Tester `retrieve()` à la main sur 5 questions (échantillon réduit d'abord).
2. Écrire le jeu de test : 20–30 questions variées (article précis, multi-articles, langage courant, FR/AR si les deux existent), en identifiant à la main les articles attendus.
3. Lancer `evaluate.py`, choisir K (compromis Recall vs bruit).
4. Compléter les sections « Analyse » et « Recommandations » du rapport avec exemples bons/mauvais.
5. Si les résultats sont faibles : filtres métadonnées, hybride BM25 + vectoriel, reranking, ou retour vers Groupe 1 (chunking).

## Configuration réelle (d'après les fichiers du Groupe 2)
- Modèle : `BAAI/bge-m3` (1024 dim, vecteurs normalisés, pas de préfixe de requête)
- Base : ChromaDB `vector_store/chroma_db`, collection `code_travail_bge_m3`, métrique cosinus, 1428 chunks
- Métadonnées : source_file, source_reference, document_title, law_name, article_number, chapter, section, language, page_range

## Remarques sur les données (à transmettre au Groupe 1 / 2)
- 284 chunks (`member_2_clean.txt`) ont `law_name` = `document_title` = nom de fichier, pas le nom de la loi.
- `page_range` est vide pour 779 chunks et vaut la plage du document entier (ex. 1-108) pour les autres : inutilisable pour citer une page.
- Le numéro d'article n'est pas unique : il se répète d'un fichier à l'autre, et un même article peut avoir plusieurs chunks. Les attendus du test utilisent donc (source_file + article_number).
- Certains `article_number` sont en lettres arabes (« الأولى », « الخامسة »…) ou « 16 المكرر ثلاث مرات ».
- 11 textes sont dupliqués (30 chunks, souvent entre member_1 et member_5) : ils créent des résultats redondants dans le top-K.
- 48 chunks font moins de 80 caractères.
- Un test de self-retrieval (chaque vecteur interrogé contre sa propre base) retrouve le bon chunk en top-1 dans 201 cas sur 204 ; les 3 échecs viennent des doublons.
