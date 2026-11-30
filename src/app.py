"""Application web — Cartographie des compétences et recommandation de profils.

Lancement :  streamlit run app.py
"""

import json
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

import engine
import llm

RESPONSES_DIR = Path(__file__).parent.parent / "data" / "responses"

# Outils déclarés -> compétence du référentiel (canal déclaratif, pas du texte libre)
SKILLS = {
    "Python / pandas": "C02",
    "SQL": "C03",
    "scikit-learn": "C11",
    "PyTorch / TensorFlow": "C13",
    "Git / GitHub": "C21",
    "Docker": "C23",
    "Streamlit / Dash": "C27",
    "Hugging Face / transformers": "C18",
    "Power BI / Tableau": "C26",
    "Airflow / pipelines de données": "C24",
}

st.set_page_config(page_title="Cartographie des compétences", page_icon="🧭", layout="wide")

# --------------------------------------------------------------------------- #
# Questionnaire
# --------------------------------------------------------------------------- #
st.title("🧭 Cartographie des compétences")
st.caption(
    "Décrivez votre parcours en langage naturel : le moteur compare le sens de vos réponses "
    "à un référentiel de compétences et recommande les profils professionnels les plus proches."
)

if "result" not in st.session_state:
    with st.form("questionnaire"):
        st.subheader("1. Votre parcours (texte libre)")
        experience = st.text_area(
            "Décrivez vos expériences : missions, stages, projets, outils utilisés.",
            height=130,
            placeholder="Ex. : j'ai nettoyé des données clients avec pandas et écrit des requêtes SQL "
            "pour le reporting mensuel.",
        )
        project = st.text_area(
            "Quel projet data vous a le plus impliqué, et qu'avez-vous fait concrètement ?",
            height=130,
            placeholder="Ex. : j'ai entraîné un modèle de classification de textes avec Hugging Face...",
        )

        st.subheader("2. Question guidée")
        guided = st.text_area(
            "Avez-vous déjà entraîné un modèle de machine learning, et sur quelles données ?",
            height=90,
            placeholder="Ex. : oui, une régression logistique sur des données de churn ; non, jamais.",
        )

        st.subheader("3. Niveau déclaré (1 = débutant, 5 = expert)")
        left, right = st.columns(2)
        likert = {
            "C04": left.slider("Programmation Python", 1, 5, 3),
            "C06": right.slider("Statistiques", 1, 5, 3),
            "C26": left.slider("Visualisation de données", 1, 5, 3),
            "C28": right.slider("Communication / présentation", 1, 5, 3),
        }

        st.subheader("4. Outils déjà pratiqués")
        skills = st.multiselect("Sélectionnez les outils que vous avez réellement utilisés", list(SKILLS))

        submitted = st.form_submit_button("Analyser mon profil", type="primary")

    if submitted:
        texts = [t for t in (experience, project, guided) if t.strip()]
        if not texts:
            st.warning("Renseignez au moins une réponse en texte libre : l'analyse est sémantique.")
            st.stop()
        with st.spinner("Calcul des embeddings et des scores sémantiques..."):
            st.session_state.result = engine.analyze(texts, likert, [SKILLS[s] for s in skills])
            st.session_state.answers = {
                "id": uuid.uuid4().hex,
                "date": datetime.now().isoformat(timespec="seconds"),
                "textes": texts,
                "likert": likert,
                "outils": skills,
            }
        # Sauvegarde structurée (exigence : collecter et stocker dans un format exploitable)
        RESPONSES_DIR.mkdir(parents=True, exist_ok=True)
        path = RESPONSES_DIR / f"{st.session_state.answers['id']}.json"
        path.write_text(json.dumps(st.session_state.answers, ensure_ascii=False, indent=2), encoding="utf-8")

# --------------------------------------------------------------------------- #
# Résultats
# --------------------------------------------------------------------------- #
result = st.session_state.get("result")
if result is None:
    st.info(
        "Méthode : embeddings SBERT multilingues → similarité cosinus avec chaque compétence "
        "du référentiel → agrégation par bloc → couverture des compétences requises par métier."
    )
    st.stop()

jobs, blocks = result["jobs"], result["blocks"]
top = jobs.iloc[0]

st.divider()
st.header("Votre profil sémantique")
st.write(engine.summary(result))

col1, col2, col3 = st.columns(3)
col1.metric("Métier recommandé", top.JobTitle, f"{top.Affinity:.0%} d'affinité")
col2.metric("Couverture des compétences", f"{top.Coverage:.0%}", top.Seniority)
col3.metric("Proximité du poste", f"{top.DescriptionSimilarity:.0%}", "similarité description")

# --- Visualisation 1 : radar des blocs de compétences -------------------------
radar = pd.concat([blocks, blocks.head(1)])  # ferme le polygone
fig_radar = px.line_polar(
    radar,
    r="score_bloc",
    theta="BlockName",
    line_close=True,
    range_r=[0, 1],
    title="Couverture par bloc de compétences",
)
fig_radar.update_traces(fill="toself")

# --- Visualisation 2 : classement des métiers --------------------------------
fig_jobs = px.bar(
    jobs.sort_values("Affinity"),
    x="Affinity",
    y="JobTitle",
    orientation="h",
    range_x=[0, 1],
    text=jobs.sort_values("Affinity").Affinity.map("{:.0%}".format),
    title="Affinité sémantique par métier",
)
fig_jobs.update_layout(yaxis_title="", xaxis_tickformat=".0%")

left, right = st.columns(2)
left.plotly_chart(fig_radar, width="stretch")
right.plotly_chart(fig_jobs, width="stretch")

# --- Top 3 explicable ---------------------------------------------------------
st.subheader("Top 3 des profils recommandés")
for rank, job in enumerate(jobs.head(3).itertuples(), start=1):
    with st.expander(f"{rank}. {job.JobTitle} — {job.Affinity:.0%}", expanded=rank == 1):
        st.write(job.Explanation)
        cols = st.columns(2)
        cols[0].table(
            job.Strengths[["Competency", "score"]].assign(score=lambda d: (d.score * 100).round(0)).rename(
                columns={"Competency": "Compétence couverte", "score": "Score (%)"}
            )
        )
        cols[1].table(
            job.Gaps[["Competency", "score"]].assign(score=lambda d: (d.score * 100).round(0)).rename(
                columns={"Competency": "Compétence à renforcer", "score": "Score (%)"}
            )
        )
        evidence = job.Strengths[job.Strengths.evidence != ""]
        if len(evidence):
            best = evidence.iloc[0]
            st.caption(f"« {best.evidence} » → {best.Competency}")

# --- Faire évoluer mon profil -------------------------------------------------
st.subheader("Faire évoluer mon profil")
labels = {
    job_id: (f"Consolider mon rôle : {title}" if job_id == top.JobID else f"Me rapprocher de : {title}")
    for job_id, title in zip(jobs.JobID, jobs.JobTitle)
}
target = st.selectbox("Objectif", list(labels.values()))
target = next(job_id for job_id, label in labels.items() if label == target)
if st.session_state.get("plan_for") != target:
    st.session_state.pop("plan_text", None)

plan = engine.growth_plan(result, target)
metric_left, metric_mid, metric_right = st.columns(3)
metric_left.metric("Affinité actuelle", f"{plan['current']:.0%}")
metric_mid.metric(
    "Affinité projetée", f"{plan['projected']:.0%}", f"+{plan['projected'] - plan['current']:.0%}"
)
metric_right.metric("Compétences à travailler", int((plan["rows"].score < 0.8).sum()))

table = plan["rows"].head(8).reset_index()
table["score"] = (table.score * 100).round(0).astype(int)
table["gain"] = (table.gain * 100).round(1)
st.dataframe(
    table[["Competency", "BlockName", "score", "gain", "statut", "Action"]].rename(
        columns={
            "Competency": "Compétence",
            "BlockName": "Bloc",
            "score": "Score actuel (%)",
            "gain": "Gain d'affinité (pts)",
            "statut": "Statut",
            "Action": "Action recommandée",
        }
    ),
    hide_index=True,
    width="stretch",
)
st.caption(
    "Projection = affinité actuelle + gain des 5 premières compétences, en supposant le niveau "
    "cible atteint. Ce n'est pas une prédiction, seulement l'effet mécanique sur la formule."
)

if st.button("Rédiger mon plan personnalisé", icon=":material/auto_awesome:"):
    text, source = llm.narrate(plan, engine.summary(result))
    st.session_state.plan_text = text or engine.plan_text(plan)
    st.session_state.plan_source = source
    st.session_state.plan_for = target

if "plan_text" in st.session_state:
    st.markdown(st.session_state.plan_text)
    if st.session_state.get("plan_source") != "omniroute":
        st.caption(f"Plan déterministe — {st.session_state.get('plan_source', 'LLM non utilisé')}.")

# --- Transparence du calcul ---------------------------------------------------
with st.expander("Détail du calcul (scores sémantiques par compétence)"):
    st.write(
        "`semantic` = cosinus calibré entre vos réponses et la compétence  ·  "
        "`declared` = Likert/case cochée normalisée  ·  `score` = max(semantic, 0.9 × declared)"
    )
    table = result["competencies"][["Competency", "BlockName", "semantic", "declared", "score"]]
    st.dataframe(table.round(3), width="stretch", hide_index=True)

if "answers" in st.session_state:
    st.download_button(
        "Télécharger mes réponses (JSON)",
        json.dumps(st.session_state.answers, ensure_ascii=False, indent=2),
        file_name="reponses.json",
        mime="application/json",
    )
    if st.button("Recommencer"):
        st.session_state.clear()
        st.rerun()
