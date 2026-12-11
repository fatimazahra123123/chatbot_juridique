import json
import os
import chromadb
import numpy as np


def clean_metadata(meta: dict) -> dict:
  """Nettoie les métadonnées pour respecter les types acceptés par ChromaDB."""
  cleaned = {}
  for k, v in meta.items():
    if v is None:
      continue
    if isinstance(v, (str, int, float, bool)):
      cleaned[k] = v
    elif isinstance(v, list):
      cleaned[k] = ", ".join(str(x) for x in v)
    else:
      cleaned[k] = str(v)
  return cleaned


def build_chromadb(
    embeddings_dir: str = "embeddings",
    persist_path: str = "vector_store/chroma_db",
    collection_name: str = "code_travail_bge_m3",
    batch_size: int = 500,
):
  # 1. Chargement des embeddings et des métadonnées
  embeddings = np.load(os.path.join(embeddings_dir, "bge_m3_embeddings.npy"))

  records = []
  jsonl_path = os.path.join(embeddings_dir, "chunks_metadata.jsonl")
  with open(jsonl_path, "r", encoding="utf-8") as f:
    for line in f:
      if line.strip():
        records.append(json.loads(line))

  assert len(records) == embeddings.shape[0], (
      f"Incohérence : {len(records)} textes vs {embeddings.shape[0]} vecteurs"
  )

  # 2. Préparation des IDs, textes et métadonnées nettoyées
  ids = []
  documents = []
  metadatas = []

  for i, rec in enumerate(records):
    chunk_id = str(rec.get("chunk_id") or f"chunk_{i}")
    text = rec.get("text") or ""

    nested_meta = (
        rec.get("metadata") if isinstance(rec.get("metadata"), dict) else {}
    )
    merged_meta = {
        **nested_meta,
        "row_index": rec.get("row_index", i),
        "chunk_index": rec.get("chunk_index", i),
        "part_index": rec.get("part_index", 1),
        "source_jsonl": rec.get("source_jsonl", ""),
    }

    ids.append(chunk_id)
    documents.append(text)
    metadatas.append(clean_metadata(merged_meta))

  vectors = embeddings.astype(np.float32)

  # 3. Initialisation de ChromaDB persistant avec la métrique cosinus
  os.makedirs(persist_path, exist_ok=True)
  client = chromadb.PersistentClient(path=persist_path)

  try:
    client.delete_collection(name=collection_name)
  except Exception:
    pass

  collection = client.create_collection(
      name=collection_name,
      metadata={"hnsw:space": "cosine"},
  )

  # 4. Insertion par lots (batching)
  for start in range(0, len(ids), batch_size):
    end = start + batch_size
    collection.add(
        ids=ids[start:end],
        embeddings=vectors[start:end].tolist(),
        documents=documents[start:end],
        metadatas=metadatas[start:end],
    )

  print(
      f"Indexation terminée : {collection.count()} chunks stockés dans"
      f" '{persist_path}'."
  )
  return collection


if __name__ == "__main__":
  build_chromadb()
