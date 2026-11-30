# AGENTS.md

Projet NLP (ECE ING5) : questionnaire Streamlit -> moteur SBERT -> recommandation de métiers.
Tout le code, les commentaires et l'UI sont en **français** ; garder cette langue.

## Commandes

```bash
# setup (venv 3.12 déjà présent dans .venv)
VIRTUAL_ENV=.venv uv pip install -r requirements.txt

.venv/bin/streamlit run app.py   # app web
.venv/bin/python engine.py       # VÉRIFICATION : personas + invariant du plan de progression
```

- Il n'y a **pas** de pytest / ruff / mypy / CI. `python engine.py` est la suite de tests :
  elle assert le top-1 de 3 personas, le score bas d'un profil hors champ, et
  `somme des gains == affinité projetée − actuelle`. Modifier le scoring sans la relancer = non vérifié.
- Premier lancement : téléchargement du modèle SBERT (~470 Mo).

## Structure et dépendances cachées

- `engine.py` est le seul endroit qui calcule. `app.py` ne fait qu'afficher/lire les DataFrames renvoyés.
- Constantes de calibration `LO/HI` (`engine.py`) mesurées sur un corpus précis : elles sont
  couplées au modèle `paraphrase-multilingual-MiniLM-L12-v2`. Changer de modèle impose de recalibrer
  (et de mettre à jour le README).
- `app.SKILLS` mappe des libellés d'outils vers des IDs `C01..C30` : doit rester cohérent avec
  `data/competencies.csv`. `engine.reference()` assert que `jobs.csv.RequiredCompetencies` ne
  cite que des IDs existants.
- `data/growth_actions.csv` est joint par `CompetencyID` dans `growth_plan()` : une compétence
  sans ligne donne `Action = NaN` à l'affichage.
- `llm.py` est **optionnel**. Règle non négociable : le LLM ne calcule ni ne choisit rien, il
  reformule le plan déjà calculé ; toute erreur -> `engine.plan_text()`. L'app doit tourner sans OmniRoute.
  `.streamlit/secrets.toml` est local (non versionné), `secrets.toml.example` est le gabarit.
- `data/responses/*.json` = réponses utilisateur réelles écrites à chaque soumission. Ne pas supprimer
  ni régénérer.

## Gotchas

- `.streamlit/config.toml` force `fileWatcherType = "poll"` et exclut `.venv` : sans ça, Streamlit
  perdait les events inotify et ne rechargeait pas `engine.py`. Ne pas revenir au watcher par défaut.
- `@lru_cache` sur `_model()`, `reference()`, `growth_actions()` : après édition d'un CSV de
  `data/`, il faut redémarrer Streamlit (`st.cache_data.clear()` ne vide pas un `lru_cache`).
- Le venv est `.venv` ; ne pas créer d'environnement ailleurs ni installer avec pip système.
- Skill projet `.agents/skills/developing-with-streamlit` : la charger avant de toucher l'UI Streamlit.
