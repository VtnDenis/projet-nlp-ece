# Support de présentation — Cartographie des compétences

**Projet NLP — ECE ING5 Data & IA**
Format conseillé : 10 slides, ~8 minutes, démo live de 3 minutes.

---

## Slide 1 — Le problème

- Un étudiant sait ce qu'il a fait, pas comment le dire dans le vocabulaire d'un référentiel.
- Un recruteur veut un score de couverture, pas un nuage de mots-clés.
- Objectif : décrire son parcours en langage naturel → obtenir les 3 métiers les plus proches, **avec une explication**.

---

## Slide 2 — Démonstration (live)

1. Remplir le questionnaire (30 s) avec un profil réel de l'équipe.
2. Montrer le radar des blocs, le classement des métiers, l'explication du top-1.
3. Ouvrir « Détail du calcul » : montrer un score sémantique et la preuve textuelle associée.

> Astuce : garder 2 profils pré-remplis (data analyst / NLP) pour éviter les aléas du live.

---

## Slide 3 — Jeu de données de référence

- 6 blocs, **30 compétences**, **8 métiers**, inspirés du ROME et de l'e-CF 3.0.
- Chaque compétence est une **phrase descriptive**, pas un mot-clé : c'est ce que SBERT sait comparer.
- Une compétence peut appartenir à plusieurs métiers (Python → Data Analyst, ML Engineer, Data Scientist…).

---

## Slide 4 — Pipeline

```
réponses libres ──découpage en phrases──> SBERT ──cosinus──> score/compétence
                                                              │
Likert + cases cochées ──────────────fusion───────────────────┤
                                                              ▼
                                        score/bloc (radar) ──> couverture métier ──> top 3
```

---

## Slide 5 — Pourquoi SBERT (et pas TF-IDF)

- TF-IDF = sac de mots : ne reconnaît que les termes déjà présents dans le référentiel.
- SBERT = phrase entière → vecteur : gère paraphrase, synonymes, changement de langue.
- Modèle **multilingue** (`paraphrase-multilingual-MiniLM-L12-v2`) : référentiel FR, réponses FR/EN.
- Le `all-MiniLM-L6-v2` de l'énoncé est monolingue anglais → écarté (ablation en slide 9).

---

## Slide 6 — La formule de scoring

$$\hat S(c) = \text{clip}\left(\frac{\cos - 0{,}15}{0{,}61 - 0{,}15}\right) \qquad
C(c) = \max\left(\hat S(c),\ 0{,}9 \times D(c)\right)$$

$$\text{Aff}(j) = 0{,}7 \times \underbrace{\frac{1}{|R(j)|}\sum_{c \in R(j)} C(c)}_{\text{couverture}} + 0{,}3 \times \underbrace{\hat S_{\text{profil, poste}}}_{\text{contexte}}$$

- **max** sur les phrases : une mention suffit.
- **calibration** : les cosinus SBERT sont compressés, les seuils doivent être lisibles.
- **0,9** sur le déclaratif : il renforce, il n'invente pas.
- **0,7 / 0,3** : le référentiel d'abord, la description du poste en contexte.

---

## Slide 7 — Explicabilité

Pour chaque recommandation :

- la décomposition du score (couverture vs description) ;
- les 3 compétences qui portent le score, avec leur pourcentage ;
- **la phrase de l'utilisateur** qui a produit le meilleur match ;
- les compétences manquantes (gap analysis).

Aucun LLM : templates déterministes, entièrement traçables.

---

## Slide 8 — Faire évoluer son profil

- Objectif au choix : *consolider mon rôle* ou *me rapprocher d'un autre métier*.
- Le gain d'affinité est **exact**, pas une heuristique : `gain = 0,7 × (1 − C) / |R(j)|`.
- Affinité projetée = actuelle + gains des 5 compétences prioritaires (48 % → 85 %).
- Statut par compétence (*acquis* / *à consolider* / *à acquérir*) + action concrète.
- Explication en langage naturel : LLM **optionnel** via OmniRoute, qui ne fait que reformuler
  les scores calculés ; sinon repli déterministe. L'app tourne sans LLM.

---

## Slide 9 — Évaluation

| Persona | Top-1 | Affinité |
|---|---|---|
| Analyste junior | Analyste Junior | 75 % |
| NLP / ML | NLP Engineer | 58 % |
| Pilotage de projet | Chef de projet Data | 67 % |
| Hors champ (marketing) | — | 16 % |

**Ablation, niveau compétence, 6 formulations paraphrasées :**

| | hit@1 | hit@5 | rang moyen |
|---|---|---|---|
| SBERT | 3/6 | 5/6 | 3,8 |
| TF-IDF | 1/6 | 1/6 | 12,7 |

Honnêteté : au niveau *métier*, le TF-IDF reste compétitif quand le vocabulaire est partagé.
C'est au niveau *compétence* — celui qui alimente la couverture et les explications — que
l'écart est net.

---

## Slide 10 — Difficultés rencontrées et solutions

- **Cosinus compressés** (0,2–0,7) → seuils arbitraires ⇒ calibration par percentiles.
- **Réponses longues** moyennées en un vecteur flou ⇒ découpage en phrases + max.
- **Likert 5/5 sans texte** ⇒ plafond à 0,9, jamais une preuve suffisante.
- **Modèle anglais suggéré par l'énoncé** ⇒ bascule multilingue, justifiée.
- **Choix du niveau d'évaluation** ⇒ ablation à deux niveaux (métier / compétence).
- **Provider LLM gratuit instable** (endpoint web public) ⇒ le LLM ne calcule rien, repli
  déterministe systématique : une panne ne casse jamais la recommandation.

---

## Slide 11 — Limites et suites

- Référentiel manuel (30 compétences) → brancher le ROME complet.
- Calibration sur petit corpus → recalcul sur réponses réelles.
- Pas de vérité terrain → annoter 100 profils, mesurer top-1/top-3.
- Bonus possibles : LLM pour reformuler l'explication, chatbot de clarification, RAG sur les fiches métiers — sans jamais remplacer le moteur de scoring.

**Conclusion :** un prototype complet, du questionnaire à l'explication, dont chaque score peut être retracé jusqu'à une phrase de l'utilisateur.
