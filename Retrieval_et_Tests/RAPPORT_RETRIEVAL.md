# Rapport de test du retrieval – Groupe 3

Chatbot RAG juridique (droit du travail et sécurité sociale, corpus en arabe)

## 1. Configuration testée

| Élément | Valeur |
|---|---|
| Modèle d'embedding | `BAAI/bge-m3` (1024 dimensions, vecteurs normalisés, sans préfixe de requête) |
| Base vectorielle | ChromaDB, collection `code_travail_bge_m3`, métrique cosinus |
| Corpus | 1428 chunks, 6 fichiers sources, langue : arabe |
| Jeu de test | 13 questions avec sources attendues + 1 question hors corpus |
| Critère de réussite | un chunk retourné correspond à (fichier source + numéro d'article) attendu |
| Code | `retriever.py`, `evaluate.py`, `test_set.json` |

## 2. Résultats

| K | Hit@K | Recall@K | Precision@K | MRR |
|---|---|---|---|---|
| 1 | 85 % | 76 % | 85 % | 0,85 |
| 3 | 100 % | 100 % | 41 % | 0,91 |
| 5 | 100 % | 100 % | 25 % | 0,91 |
| 10 | 100 % | 100 % | 12 % | 0,91 |

- **Hit@1 = 85 %** : pour 11 questions sur 13, le bon article est classé premier.
- **Hit@3 = Recall@3 = 100 %** : toutes les sources attendues sont dans les 3 premiers résultats, y compris pour les questions qui demandent plusieurs articles (Q10 : 3 articles, Q11 : 2 articles).
- **Precision@K diminue quand K augmente** : c'est normal, car chaque question n'a que 1 à 3 articles pertinents. Augmenter K au-delà de 3 ajoute du bruit sans retrouver d'article supplémentaire.
- Aucune question n'a échoué : il n'y a pas de source attendue absente du top-10.

## 3. Exemples de bons résultats

**Q04 – « كم مرة في الشهر يجب أداء الأجر للعمال؟ »** (combien de fois par mois le salaire doit-il être versé ?)
Le bon article (Art. 363, `member_4`) est en rang 1 avec un score de 0,755. Le deuxième résultat (Art. 377, pourboires) a un score nettement plus bas (0,669).

**Q02 – « ما هي مدة الشغل العادية في الأسبوع؟ »** (durée normale du travail par semaine)
Art. 184 en rang 1, score 0,738 (écart de 0,10 avec le deuxième résultat). L'article contient la réponse (44 heures par semaine).

**Q01 – « ما هو مبلغ التعويض عن الفصل؟ »** (montant de l'indemnité de licenciement)
Art. 53 en rang 1 (score 0,675). Les articles voisins retournés (Art. 55 sur la période de référence du salaire, Art. 350 sur la prime d'ancienneté) sont liés au sujet, donc utiles comme contexte.

## 4. Exemples de résultats imparfaits

**Q03 – « كم عدد مندوبي الأجراء حسب عدد الأجراء؟ »** (nombre de délégués du personnel selon l'effectif)
L'article attendu (Art. 433) est en **rang 2** (0,666), derrière l'Art. 66 (0,683), qui parle du licenciement économique et qui mentionne aussi les délégués du personnel et un seuil de dix salariés. L'écart de score est très faible (0,017) : le modèle confond « article qui mentionne les délégués » et « article qui fixe leur nombre ».

**Q13 – « كيف يحتسب التعويض عن الساعات الإضافية في نظام الضمان الاجتماعي؟ »** (calcul de l'indemnité pour heures supplémentaires dans le régime de sécurité sociale)
L'article attendu (Art. 75 de la loi sur la sécurité sociale) est en **rang 3** (0,679). Les rangs 1 et 2 sont l'Art. 198 et l'Art. 202 du Code du travail, qui traitent aussi des heures supplémentaires. L'Art. 75 renvoie lui-même à l'Art. 202 : les résultats du Code du travail sont donc proches de la bonne réponse, mais pas de la loi demandée. Le mot « الضمان الاجتماعي » dans la question n'a pas suffi à faire passer la loi sur la sécurité sociale en premier.

**Résultats parasites d'une autre loi.** Dans Q01 (rang 4) et Q02 (rang 5) apparaissent des articles de `member_2_clean` (travailleurs domestiques) qui traitent du même sujet pour un autre régime. Ils sont sémantiquement proches mais ne répondent pas à la question générale.

## 5. Analyse

- **Pertinence** : très bonne. Le bon article est dans le top-3 pour 13 questions sur 13.
- **Confusion entre articles voisins ou de lois différentes** : c'est le défaut principal (Q03, Q13, résultats parasites de `member_2`). Le modèle comprend le thème mais pas toujours la loi ou le point précis demandé.
- **Contexte manquant** : certains articles renvoient à d'autres (par exemple l'Art. 75 de la loi sur la sécurité sociale renvoie à l'Art. 202 du Code du travail). Le chatbot ne trouvera pas la règle complète s'il ne récupère que l'article cité.
- **Références** : le numéro d'article et le fichier sont toujours corrects dans les résultats observés. En revanche, la référence affichée est peu lisible : `law_name` vaut `65.99_16-7-2026` (et non « مدونة الشغل »), `member_2_clean` pour la loi sur le travail domestique, et `p. 1-108` est la plage de tout le document, pas la page de l'article.
- **Scores** : les bons résultats en rang 1 ont un score de 0,675 à 0,755. La question hors corpus (« عقوبة السرقة في القانون الجنائي ») a un meilleur score de 0,518, nettement inférieur aux bons résultats observés (≥ 0,666).

## 6. Recommandations

1. **K recommandé : 3** pour l'étape de génération (100 % de Hit et de Recall, peu de bruit). Garder **K = 5** si le chatbot doit répondre à des questions qui couvrent plusieurs articles, et récupérer 10 candidats seulement si un reranker est ajouté.
2. **Seuil de score minimal (`min_score`) : environ 0,60 à titre provisoire.** Il écarte la question hors corpus (0,518) et garde tous les bons résultats testés. Il repose sur une seule question hors corpus : il faut le confirmer avec 5 à 10 autres questions hors sujet avant de le fixer.
3. **Filtres de métadonnées par loi** (`source_file` ou `law_name`) quand la question nomme un texte (« الضمان الاجتماعي », « الإضراب », « العمال المنزليين »). Cela corrigerait Q13 et les résultats parasites de `member_2`. Cela demande au Groupe 1 de corriger `law_name`.
4. **Reranking** avec un cross-encoder multilingue (par exemple `BAAI/bge-reranker-v2-m3`) sur les 10 premiers résultats, pour départager les cas de scores très proches (Q03, écart de 0,017).
5. **Recherche hybride** (BM25 + vecteurs) pour les questions qui citent un numéro d'article ou un terme exact (« المادة 202 »).
6. **Récupération des articles référencés** : quand un chunk contient « طبقا لأحكام المادة N », ajouter le chunk de l'article N au contexte.
7. **Corrections de données pour les Groupes 1 et 2** :
   - remplacer `law_name` (nom de fichier ou date) par le vrai nom de la loi ;
   - corriger `page_range` (vide pour 779 chunks, plage du document entier pour les autres) ;
   - supprimer ou fusionner les 11 textes dupliqués (30 chunks) ;
   - normaliser `article_number` (valeurs en lettres arabes comme « الأولى », ou « 16 المكرر ثلاث مرات »).

## 7. Limites de ce test

- Seulement **13 questions** : les pourcentages bougent de 8 points à chaque question.
- Les questions ont été rédigées à partir du texte des articles : les scores sont probablement **optimistes** par rapport à de vraies questions d'utilisateurs, plus vagues ou en dialecte.
- Une seule source jugée correcte par question (sauf Q10, Q11) : pour Q13, les Art. 198 et 202 du Code du travail sont en partie pertinents, donc le résultat « rang 3 » est plus sévère que la réalité.
- Une seule question hors corpus, donc le seuil de score est provisoire.
- Aucune question en français, ni en dialecte, ni avec des fautes.
- Le contenu des réponses n'est pas évalué : seul le retrieval l'est (la génération par un LLM est une phase suivante).

## 8. Prochaines étapes

1. Ajouter 10 à 15 questions (langage courant, questions vagues, questions hors corpus) pour arriver à 25-30.
2. Mesurer l'effet du filtre par loi et du reranker sur Q03 et Q13.
3. Revoir les erreurs en réunion avec les Groupes 1 et 2 (problèmes de métadonnées et de doublons).
