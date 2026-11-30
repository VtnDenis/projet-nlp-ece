# Cartographie des compétences : recommandation de profils par analyse sémantique

**Projet NLP, ECE ING5 Data & IA**

Un utilisateur décrit son parcours en langage naturel dans un questionnaire web. Le moteur
compare le **sens** de ses réponses à un référentiel de compétences (embeddings SBERT +
similarité cosinus), calcule un **score de couverture** par bloc de compétences puis une
**affinité** pour chaque métier, et recommande les 3 profils les plus adaptés avec une
explication auditable.

## Aperçu

![Questionnaire Streamlit](assets/streamlit-questionnaire.png)

![Résultats : radar des blocs et classement des métiers](assets/streamlit-resultats.png)

![Détail du top 1 : décomposition, forces et gaps](assets/streamlit-top3.png)

## Démarrage

```bash
# moteur + application
uv venv .venv --python 3.12
VIRTUAL_ENV=.venv uv pip install -r requirements.txt
.venv/bin/streamlit run src/app.py

# auto-vérification du moteur (3 personas + 1 profil hors champ)
.venv/bin/python src/engine.py

```

Premier lancement : téléchargement du modèle SBERT (~470 Mo), ensuite mis en cache.

## Structure

```
src/app.py             application Streamlit (questionnaire -> résultats)
src/engine.py          moteur : embeddings, scoring, explicabilité, plan de progression
src/llm.py             narration optionnelle via OmniRoute (repli déterministe sinon)
data/competencies.csv  30 compétences, 6 blocs, descriptions en langage naturel
data/jobs.csv          8 métiers, compétences requises + description de poste
data/growth_actions.csv  actions concrètes par compétence (plan d'action)
data/responses/        réponses utilisateur sauvegardées (JSON)
```

## Jeu de données de référence

Référentiel construit manuellement en s'inspirant de deux cadres publics :
[ROME](https://www.data.gouv.fr/datasets/repertoire-operationnel-des-metiers-et-des-emplois-rome/)
(intitulés et activités des métiers) et
[e-CF 3.0](https://assets.ide-conseil-webmarketing.fr/wp-content/uploads/2019/05/European-e-Competence-Framework-3.0_FR.pdf)
(découpage en blocs de compétences).

| Bloc | Compétences | Exemples de métiers concernés |
|---|---|---|
| Analyse de données | C01–C05 | Data Analyst, Data Engineer |
| Statistiques | C06–C10 | Data Scientist, Data Analyst |
| Machine Learning | C11–C15 | ML Engineer, Data Scientist |
| NLP | C16–C20 | NLP Engineer |
| Ingénierie et déploiement | C21–C25 | ML Engineer, Data Engineer |
| Visualisation et communication | C26–C30 | BI Analyst, Chef de projet Data |

Chaque compétence est une **phrase descriptive** (« Nettoyer et préparer un jeu de données :
valeurs manquantes, doublons, formats, données aberrantes ») et non un mot-clé isolé : c'est
la phrase qui porte du sens pour SBERT. Chaque métier référence une liste de compétences
(`C01;C02;...`), une compétence pouvant appartenir à plusieurs métiers.

Prétraitement : minuscules, accents et espaces normalisés. Pas de stemming ni de suppression
de stop words : SBERT est entraîné sur des phrases naturelles et un nettoyage agressif
détruirait le contexte.

## Méthode

1. **Encodage.** `paraphrase-multilingual-MiniLM-L12-v2` encode chaque phrase de l'utilisateur
   et chaque description de compétence en un vecteur dense. Multilingue : le référentiel est
   francophone, les réponses peuvent mélanger français et anglais.
2. **Similarité.** Matrice cosinus réponses × compétences ; on retient le **max** par
   compétence (une mention suffit comme évidence ; moyenner diluerait le signal).
3. **Calibration.** Les cosinus SBERT sont compressés : `S = clip((cos - 0.15) / (0.61 - 0.15))`,
   bornes mesurées sur le corpus de démonstration (p25 et p99 sur 180 paires).
4. **Fusion avec le déclaratif.** `C(c) = max(S(c), 0.9 × Likert_normalisé)` : une case cochée
   ou une note de 5/5 renforce une compétence mais ne peut pas en inventer une.
5. **Agrégation.** Score de bloc (radar) = moyenne des compétences du bloc.
6. **Affinité métier.** `Aff = 0.7 × couverture_des_compétences_requises + 0.3 × similarité
   avec la description du poste`. Les deux termes sont affichés séparément dans l'interface.
7. **Explication.** Template déterministe : décomposition du score, top 3 des compétences
   contributrices, extrait de la réponse qui porte le score, compétences manquantes (gaps).

## Faire évoluer mon profil

L'application ne se contente pas de classer les métiers : pour un objectif choisi
(*consolider mon rôle actuel* ou *me rapprocher d'un autre métier*), elle calcule les
compétences à travailler et le gain d'affinité attendu.

Le gain n'est pas une heuristique : la couverture étant une moyenne, faire passer une
compétence `c` à 1.0 augmente l'affinité de

```
gain(c)     = W_COVERAGE * (1 - C(c)) / |R(j)|
projetée(j) = min(1, affinité(j) + somme des gains des k compétences retenues)
```

Les compétences sont triées par gain décroissant, avec un statut (*acquis* ≥ 80 %,
*à consolider* 50–80 %, *à acquérir* < 50 %) et une action concrète issue de
`data/growth_actions.csv` (projet guidé, exercices, livrable, avec durée et ressource).

La projection est explicitement présentée comme une hypothèse (« niveau cible atteint »),
pas comme une prédiction. Invariant testé dans `engine.py` :
`somme des gains == affinité projetée − affinité actuelle`.

## Bonus : narration LLM via OmniRoute (optionnel)

Le bouton « Rédiger mon plan personnalisé » envoie au LLM **uniquement** le plan déjà
calculé (métier visé, scores, gains, statuts, actions) et lui demande une reformulation.
Le LLM ne calcule rien, ne choisit rien, n'invente rien : c'est une couche de rédaction.

```bash
# installation locale (fait une fois)
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.1/install.sh | bash
nvm install 22 && npm install -g omniroute
omniroute serve --headless          # endpoint OpenAI-compatible sur :20128/v1
```

Configuration dans `.streamlit/secrets.toml` (modèle fourni : `secrets.toml.example`) :

```toml
[omniroute]
base_url = "http://localhost:20128/v1"
api_key  = "clé créée dans le dashboard OmniRoute"
model    = "ddgw/gpt-5.4-mini"   # provider keyless gratuit, aucun compte requis
```

Garde-fous :

- timeout 20 s, toute exception retombe sur `engine.plan_text()` (texte déterministe) ;
- le prompt ne contient que des données calculées ;
- post-contrôle : si le LLM cite une compétence absente du plan, la réponse est rejetée
  et le repli déterministe s'affiche ;
- **l'application reste entièrement fonctionnelle sans OmniRoute** (exigence de l'énoncé).

## Résultats

| Persona | Top-1 | Affinité |
|---|---|---|
| Analyste junior (pandas, SQL, dashboards) | Analyste Junior | 75 % |
| NLP / ML engineer (transformers, SBERT, Docker) | NLP Engineer | 58 % |
| Pilotage de projet (jalons, comité de direction) | Chef de projet Data | 67 % |
| Hors champ (marketing digital) | aucun | 16 % |

Ablation TF-IDF vs SBERT :

- au niveau **métier**, un TF-IDF est compétitif quand l'utilisateur reprend le vocabulaire du
  référentiel, c'est rapporté tel quel ;
- au niveau **compétence**, sur 6 formulations paraphrasées sans vocabulaire commun :
  **SBERT hit@1 = 3/6, hit@5 = 5/6, rang moyen 3,8** contre **TF-IDF 1/6, 1/6, rang moyen 12,7**.

Exemple de plan de progression (profil « Data Analyst ») : pour viser Data Engineer,
affinité **48 % → 85 %** en travaillant 6 compétences, dont Docker, pipelines et Git, chacune
avec une action concrète et son gain en points d'affinité.

## Limites

- Référentiel curé à la main (30 compétences) : couverture métier partielle.
- Calibration fixée sur un petit corpus : à recalculer sur des réponses réelles.
- Le `max` sur les unités peut surévaluer une compétence sur une phrase longue.
- Évaluation par personas (n petit) faute de vérité terrain annotée.
- Le provider gratuit utilisé pour la narration (DuckDuckGo web) est un endpoint public non
  contractuel : il peut disparaître, d'où le repli déterministe systématique.

## Conformité aux exigences

| Exigence | Implémentation |
|---|---|
| 1. Questionnaire web | 2 questions ouvertes, 1 question guidée, 4 Likert, 1 sélection multiple d'outils |
| 2. Jeu de données de référence | 2 CSV structurés, origine et prétraitement documentés (README) |
| 3. Moteur d'analyse sémantique | SBERT multilingue, normalisation, cosinus, choix justifié et comparé à TF-IDF |
| 4. Mécanisme de scoring | calibration, fusion texte/déclaratif, agrégation par bloc, affinité pondérée, seuils |
| 5. Système de recommandation | top 3, score, contributeurs, preuve textuelle, gaps, explication par template |
| 6. Visualisation | radar des 6 blocs, barres des 8 métiers, tableau de détail du calcul |
| Bonus A (LLM) | narration du plan via OmniRoute, avec repli déterministe et garde-fou anti-hallucination |
