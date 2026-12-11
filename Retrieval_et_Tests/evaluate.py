"""
Évaluation du retrieval : compare plusieurs valeurs de K sur un jeu de questions.

    python evaluate.py --test-set test_set.json --ks 1 3 5 10 --out report

Métriques (par K) :
    Hit@K   : % de questions dont AU MOINS une source attendue est dans le top-K
    Recall@K: part moyenne des sources attendues retrouvées dans le top-K
    MRR     : 1 / rang de la première bonne source (moyenne)
    Precision@K : part moyenne de chunks pertinents parmi les K retournés

Une source attendue = {"source_file": ..., "article_number": ..., "text_contains": ...} (champs optionnels).
Un chunk est pertinent si ses métadonnées correspondent à l'une des sources attendues.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from retriever import Retriever, RetrievalConfig, METADATA_KEYS


def is_match(hit, expected: dict) -> bool:
    """Un chunk correspond à une source attendue si TOUS les champs de `expected` correspondent.

    Champs possibles : n'importe quelle métadonnée (source_file, article_number, ...)
    et "text_contains" (extrait qui doit figurer dans le texte du chunk). Ce dernier sert
    à départager les articles dont le numéro existe dans plusieurs lois d'un même fichier.
    """
    for key, val in expected.items():
        if key == "text_contains":
            if val not in hit.text:
                return False
            continue
        mk = METADATA_KEYS.get(key, key)
        got = hit.metadata.get(mk, hit.metadata.get(key))
        if got is None or str(got).strip().lower() != str(val).strip().lower():
            return False
    return True


def evaluate(retriever: Retriever, test_set: list[dict], ks: list[int]):
    kmax = max(ks)
    rows = []
    for item in test_set:
        hits = retriever.retrieve(item["question"], k=kmax)
        expected = item["expected_sources"]
        # rang (1-based) de chaque source attendue, None si absente
        found_rank = []
        for exp in expected:
            rk = next((h.rank for h in hits if is_match(h, exp)), None)
            found_rank.append(rk)
        rel_flags = [any(is_match(h, e) for e in expected) for h in hits]
        rows.append({"id": item.get("id"), "question": item["question"], "expected": expected,
                     "found_rank": found_rank, "rel_flags": rel_flags, "hits": hits,
                     "category": item.get("category", "")})

    # Questions hors corpus (aucune source attendue) : exclues des métriques,
    # mais leur meilleur score est affiché dans le rapport (aide à fixer min_score).
    oos = [r for r in rows if not r["expected"]]
    rows = [r for r in rows if r["expected"]]
    for r in oos:
        r["category"] = "hors corpus"
    summary = {}
    for k in ks:
        hit = rec = prec = mrr = 0.0
        for r in rows:
            ranks = [x for x in r["found_rank"] if x is not None and x <= k]
            hit += 1 if ranks else 0
            rec += len(ranks) / len(r["expected"])
            prec += sum(r["rel_flags"][:k]) / k
            firsts = [x for x in r["found_rank"] if x is not None and x <= k]
            mrr += 1 / min(firsts) if firsts else 0
        n = len(rows)
        summary[k] = {"hit": hit / n, "recall": rec / n, "precision": prec / n, "mrr": mrr / n}
    summary['_out_of_scope'] = [{'question': r['question'], 'top_score': r['hits'][0].score if r['hits'] else None} for r in oos]
    return rows, summary


def write_report(rows, summary, ks, cfg: RetrievalConfig, out: Path):
    L = ["# Rapport de test du retrieval", "",
         "## Configuration", "",
         f"- Backend : `{cfg.backend}` – métrique : `{cfg.metric}`",
         f"- Modèle d'embedding : `{cfg.model_name}` (préfixe requête : `{cfg.query_prefix!r}`)",
         f"- Nombre de questions : {len(rows)}", "",
         "## Résultats par valeur de K", "",
         "| K | Hit@K | Recall@K | Precision@K | MRR |", "|---|---|---|---|---|"]
    for k in ks:
        s = summary[k]
        L.append(f"| {k} | {s['hit']:.0%} | {s['recall']:.0%} | {s['precision']:.0%} | {s['mrr']:.2f} |")

    kmax = max(ks)
    if summary.get("_out_of_scope"):
        L += ["", "## Questions hors corpus (meilleur score obtenu)", ""]
        for o in summary["_out_of_scope"]:
            L.append(f"- {o['question']} → score top-1 = {o['top_score']:.3f}")
    good = [r for r in rows if r["found_rank"] and any(x == 1 for x in r["found_rank"])]
    bad = [r for r in rows if not any(x is not None for x in r["found_rank"])]
    mid = [r for r in rows if r not in good and r not in bad]

    def block(r):
        out = [f"### {r['id'] or ''} – {r['question']}", "",
               f"- Attendu : {r['expected']}",
               f"- Rang des sources attendues : {r['found_rank']}", ""]
        for h in r["hits"][:5]:
            mark = "✅" if r["rel_flags"][h.rank - 1] else "❌"
            snippet = h.text.replace("\n", " ")[:160]
            out.append(f"  {mark} #{h.rank} (score {h.score:.3f}) {h.source_ref} — {snippet}…")
        out.append("")
        return out

    L += ["", "## Exemples de bons résultats (source attendue au rang 1)", ""]
    for r in good[:3]: L += block(r)
    L += ["## Résultats partiels (source trouvée mais pas au rang 1)", ""]
    for r in mid[:3]: L += block(r)
    L += [f"## Mauvais résultats (source absente du top-{kmax})", ""]
    for r in bad[:5]: L += block(r)

    L += ["## Analyse (à compléter manuellement)", "",
          "- **Pertinence** : …", "- **Contexte manquant** (exceptions, conditions séparées de l'article) : …",
          "- **Mauvaises références d'article** : …", "- **Passages hors sujet** : …", "",
          "## Recommandations (à compléter)", "",
          "- K recommandé : …  (justification : courbe Recall@K vs Precision@K)",
          "- Filtres de métadonnées (loi, langue) : …",
          "- Recherche hybride BM25 + vectoriel (utile pour les numéros d'article exacts) : …",
          "- Reranking (cross-encoder) : …",
          "- Ajustement du chunking / overlap à discuter avec le Groupe 1 : …", ""]
    out.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", default="test_set.json")
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5, 10])
    ap.add_argument("--out", default="retrieval_report")
    ap.add_argument("--db", default="vector_store/chroma_db")
    ap.add_argument("--collection", default="code_travail_bge_m3")
    ap.add_argument("--model", default="BAAI/bge-m3")
    ap.add_argument("--prefix", default="")
    a = ap.parse_args()

    cfg = RetrievalConfig(db_path=a.db, collection=a.collection, model_name=a.model, query_prefix=a.prefix)
    ts = json.loads(Path(a.test_set).read_text(encoding="utf-8"))
    rows, summary = evaluate(Retriever(cfg), ts, a.ks)
    write_report(rows, summary, a.ks, cfg, Path(a.out + ".md"))
    Path(a.out + ".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    for k in a.ks:
        print(k, {m: round(v, 3) for m, v in summary[k].items()})
    print(f"Rapport écrit : {a.out}.md")
