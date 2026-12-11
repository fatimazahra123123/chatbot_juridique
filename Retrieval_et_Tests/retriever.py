"""
Module de retrieval pour le chatbot RAG juridique (Groupe 3 / Personne 6).

Fonctionnement :
    question -> prétraitement -> embedding (MÊME modèle que le Groupe 2)
             -> recherche top-K dans la base vectorielle
             -> chunks + métadonnées + score + référence de source

Utilisation :
    from retriever import Retriever, RetrievalConfig
    r = Retriever(RetrievalConfig(db_path="./chroma_db", collection="lois"))
    for hit in r.retrieve("Quel est le délai de préavis ?", k=5):
        print(hit.rank, hit.score, hit.source_ref)

Backends supportés : ChromaDB (par défaut) et FAISS.
Adapter uniquement la classe RetrievalConfig et, si besoin, les noms de champs
de métadonnées (voir METADATA_KEYS) selon ce que livrent les Groupes 1 et 2.
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Optional, Protocol


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------
@dataclass
class RetrievalConfig:
    # --- base vectorielle (infos fournies par le Groupe 2) ---
    backend: str = "chroma"                 # "chroma" | "faiss"
    db_path: str = "vector_store/chroma_db" # dossier Chroma ou fichier .faiss
    collection: str = "code_travail_bge_m3" # nom de collection (Chroma)
    faiss_chunks_path: str = "./chunks.jsonl"  # texte+métadonnées, même ordre que l'index FAISS

    # --- modèle d'embedding (DOIT être identique à celui du Groupe 2) ---
    model_name: str = "BAAI/bge-m3"          # manifest.json du Groupe 2
    query_prefix: str = ""                  # BGE-M3 : pas de préfixe
    normalize_embeddings: bool = True

    # --- recherche ---
    top_k: int = 5
    metric: str = "cosine"                  # "cosine" | "l2" | "ip" (doit suivre la config de l'index)
    min_score: Optional[float] = None       # seuil de similarité (None = pas de filtre)

    # --- prétraitement de la requête ---
    lowercase: bool = False
    strip_accents: bool = False             # ne mettre True que si le corpus a été traité ainsi
    # Doit refléter le prétraitement fait sur les chunks par le Groupe 2.


# Noms des champs de métadonnées (à aligner avec le schéma du Groupe 1).
METADATA_KEYS = {
    "source_file": "source_file",
    "doc_title": "document_title",
    "law_name": "law_name",
    "article": "article_number",
    "chapter": "chapter",
    "section": "section",
    "page": "page_range",
    "language": "language",
}


# --------------------------------------------------------------------------
# Résultat
# --------------------------------------------------------------------------
@dataclass
class RetrievedChunk:
    rank: int
    chunk_id: str
    text: str
    score: float                # similarité : plus grand = plus proche
    metadata: dict = field(default_factory=dict)
    source_ref: str = ""        # ex. "Code du travail – Art. 12 (code_travail.pdf, p. 4)"

    def to_dict(self) -> dict:
        return asdict(self)


def build_source_ref(meta: dict) -> str:
    """Construit une référence lisible pour citer la base légale."""
    k = METADATA_KEYS
    name = meta.get(k["law_name"]) or meta.get(k["doc_title"]) or meta.get(k["source_file"]) or "Source inconnue"
    # Certains law_name valent le nom du fichier (ex. "member_2_clean") : on le signale tel quel.
    parts = [str(name)]
    if meta.get(k["chapter"]):
        parts.append(str(meta[k["chapter"]]))
    if meta.get(k["article"]):
        parts.append(f"Art. {meta[k['article']]}")
    ref = " – ".join(parts)
    loc = []
    if meta.get(k["source_file"]):
        loc.append(str(meta[k["source_file"]]))
    if meta.get(k["page"]) not in (None, ""):
        loc.append(f"p. {meta[k['page']]}")
    if loc:
        ref += f" ({', '.join(loc)})"
    return ref


# --------------------------------------------------------------------------
# Embedding de la requête
# --------------------------------------------------------------------------
class QueryEmbedder(Protocol):
    def embed_query(self, text: str) -> list[float]: ...


class SentenceTransformerEmbedder:
    """Même modèle et même normalisation que le Groupe 2."""

    def __init__(self, model_name: str, normalize: bool = True):
        from sentence_transformers import SentenceTransformer  # import tardif
        self.model = SentenceTransformer(model_name)
        self.normalize = normalize

    def embed_query(self, text: str) -> list[float]:
        vec = self.model.encode(text, normalize_embeddings=self.normalize)
        return vec.tolist()


def preprocess_query(q: str, cfg: RetrievalConfig) -> str:
    q = unicodedata.normalize("NFC", q)
    q = re.sub(r"\s+", " ", q).strip()
    if cfg.lowercase:
        q = q.lower()
    if cfg.strip_accents:
        q = "".join(c for c in unicodedata.normalize("NFD", q) if unicodedata.category(c) != "Mn")
    return cfg.query_prefix + q


# --------------------------------------------------------------------------
# Backends
# --------------------------------------------------------------------------
class ChromaStore:
    def __init__(self, cfg: RetrievalConfig):
        import chromadb
        self.client = chromadb.PersistentClient(path=cfg.db_path)
        self.col = self.client.get_collection(cfg.collection)
        self.metric = cfg.metric

    def count(self) -> int:
        return self.col.count()

    def search(self, vec, k, where=None):
        res = self.col.query(
            query_embeddings=[vec], n_results=k, where=where,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        for cid, doc, meta, dist in zip(res["ids"][0], res["documents"][0],
                                        res["metadatas"][0], res["distances"][0]):
            # Chroma renvoie une DISTANCE : on la convertit en similarité.
            if self.metric == "cosine":
                score = 1.0 - dist
            elif self.metric == "ip":
                score = 1.0 - dist
            else:  # l2
                score = -dist
            out.append((cid, doc, meta or {}, float(score)))
        return out


class FaissStore:
    def __init__(self, cfg: RetrievalConfig):
        import faiss
        self.index = faiss.read_index(cfg.db_path)
        self.records = [json.loads(l) for l in Path(cfg.faiss_chunks_path).read_text(encoding="utf-8").splitlines() if l.strip()]
        if self.index.ntotal != len(self.records):
            raise ValueError(f"Index FAISS ({self.index.ntotal}) et chunks ({len(self.records)}) désalignés")
        self.metric = cfg.metric

    def count(self) -> int:
        return self.index.ntotal

    def search(self, vec, k, where=None):
        import numpy as np
        fetch = k if not where else min(self.index.ntotal, k * 20)  # sur-échantillonnage pour filtrer
        scores, idx = self.index.search(np.array([vec], dtype="float32"), fetch)
        out = []
        for s, i in zip(scores[0], idx[0]):
            if i < 0:
                continue
            rec = self.records[i]
            meta = rec.get("metadata", {})
            if where and not all(meta.get(a) == b for a, b in where.items()):
                continue
            sc = float(s) if self.metric in ("cosine", "ip") else -float(s)
            out.append((rec["id"], rec["text"], meta, sc))
            if len(out) == k:
                break
        return out


# --------------------------------------------------------------------------
# Retriever
# --------------------------------------------------------------------------
class Retriever:
    def __init__(self, cfg: RetrievalConfig, embedder: Optional[QueryEmbedder] = None, store=None):
        self.cfg = cfg
        self.embedder = embedder or SentenceTransformerEmbedder(cfg.model_name, cfg.normalize_embeddings)
        if store is not None:
            self.store = store
        elif cfg.backend == "chroma":
            self.store = ChromaStore(cfg)
        elif cfg.backend == "faiss":
            self.store = FaissStore(cfg)
        else:
            raise ValueError(f"backend inconnu : {cfg.backend}")

    def retrieve(self, question: str, k: Optional[int] = None,
                 filters: Optional[dict] = None) -> list[RetrievedChunk]:
        """Retourne les top-K chunks les plus similaires.

        filters : filtre exact sur métadonnées, ex. {"law_name": "Code du travail"}
        """
        if not question or not question.strip():
            raise ValueError("Question vide")
        k = k or self.cfg.top_k
        vec = self.embedder.embed_query(preprocess_query(question, self.cfg))
        raw = self.store.search(vec, k, where=filters)
        hits = [
            RetrievedChunk(rank=i + 1, chunk_id=cid, text=doc, score=sc,
                           metadata=meta, source_ref=build_source_ref(meta))
            for i, (cid, doc, meta, sc) in enumerate(raw)
            if self.cfg.min_score is None or sc >= self.cfg.min_score
        ]
        return hits

    def format_context(self, hits: list[RetrievedChunk]) -> str:
        """Contexte prêt à injecter dans le prompt du LLM (phase suivante)."""
        return "\n\n".join(f"[{h.rank}] {h.source_ref}\n{h.text}" for h in hits)


# --------------------------------------------------------------------------
# CLI : python retriever.py "ma question" -k 5
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--db", default="vector_store/chroma_db")
    ap.add_argument("--collection", default="code_travail_bge_m3")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()
    r = Retriever(RetrievalConfig(db_path=a.db, collection=a.collection, model_name=a.model, query_prefix=a.prefix))
    for h in r.retrieve(a.question, k=a.k):
        print(f"#{h.rank}  score={h.score:.3f}  {h.source_ref}\n    {h.text[:200]}...\n")
