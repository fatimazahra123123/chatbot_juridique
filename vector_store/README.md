# Vector Store — ChromaDB (Phase 1)

Ce module construit et sauvegarde la base vectorielle persistante **ChromaDB** à partir des embeddings `BAAI/bge-m3` et des métadonnées alignées (`1 428 chunks`).

## Paramètres de la collection
- **Chemin de persistance :** `vector_store/chroma_db`
- **Nom de la collection :** `code_travail_bge_m3`
- **Métrique de similarité :** `cosine` (`hnsw:space: "cosine"`)
- **Dimension des vecteurs :** `1024` (`float32`, normalisés L2)

## Exécution (génération de la base)
```bash
pip install chromadb numpy
python vector_store/build_chromadb.py
