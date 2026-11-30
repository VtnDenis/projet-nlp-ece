"""Moteur d'analyse sémantique et de recommandation de profils professionnels.

Pipeline :
    réponses en langage naturel ──SBERT──> vecteurs ──cosinus──> score par compétence
    ──agrégation──> score par bloc ──couverture──> score par métier ──> top 3 explicable

Choix de conception :
  - SBERT multilingue : encode des phrases entières (pas des mots), gère le français,
    et place des paraphrases proches dans l'espace vectoriel. C'est ce qui distingue
    l'analyse sémantique d'un simple comptage de mots-clés.
  - score par compétence = max des similarités sur toutes les réponses (une mention suffit
    comme évidence ; moyenner diluerait le signal).
  - calibration linéaire : les cosinus SBERT sont compressés (~0.2-0.7), donc on les ramène
    dans [0, 1] avant d'appliquer des seuils.
  - fusion texte + déclaratif : max(sémantique, 0.9 * Likert/case) : deux canaux d'évidence,
    on garde le plus favorable sans qu'un Likert 5/5 puisse inventer une compétence.
  - affinité métier = 0.7 * couverture des compétences requises + 0.3 * proximité avec la
    description du poste. Les compétences requises sont la cible du référentiel, la
    description apporte le contexte.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent.parent / "data"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"

LO, HI = 0.15, 0.61  # bornes de calibration : 25e et 99e percentiles des cosinus mesures
# sur le corpus de demonstration (180 paires reponse x competence)
TAU = 0.5  # seuil au-delà duquel une compétence est considérée couverte
W_COVERAGE, W_DESC = 0.7, 0.3  # poids des deux termes du score d'affinité
DECLARED_WEIGHT = 0.9  # un Likert / une case cochée ne vaut jamais 100 % d'une preuve texte


def normalize(text: str) -> str:
    """Minuscules, accents supprimés, espaces compactés (léger nettoyage, sans stemming)."""
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode()
    return re.sub(r"\s+", " ", text.lower()).strip()


def split_units(texts: list[str]) -> list[str]:
    """Découpe les réponses libres en unités de sens (phrases) pour un matching plus fin."""
    units = []
    for text in texts:
        for chunk in re.split(r"[.;!?\n]+", str(text)):
            if len(chunk.strip()) >= 3:
                units.append(chunk.strip())
    return units


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL_NAME)


def encode(texts: list[str]) -> np.ndarray:
    """Encode des textes en vecteurs unitaires (cosinus = produit scalaire)."""
    vectors = _model().encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)
    return np.atleast_2d(vectors)


@lru_cache(maxsize=1)
def reference() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Charge et encode le référentiel (compétences + métiers). Encodage fait une seule fois."""
    competencies = pd.read_csv(DATA_DIR / "competencies.csv")
    jobs = pd.read_csv(DATA_DIR / "jobs.csv")
    known = set(competencies.CompetencyID)
    for job_id, required in zip(jobs.JobID, jobs.RequiredCompetencies):
        missing = set(required.split(";")) - known
        assert not missing, f"{job_id} référence des compétences inconnues : {missing}"
    return competencies, jobs, encode(competencies.Description.tolist()), encode(jobs.JobDescription.tolist())


def calibrate(raw: np.ndarray | float) -> np.ndarray | float:
    """Ramène un cosinus brut dans [0, 1] : sous LO -> 0, au-dessus de HI -> 1."""
    return np.clip((raw - LO) / (HI - LO), 0.0, 1.0)


def analyze(
    free_texts: list[str],
    likert: dict[str, float] | None = None,
    checked: list[str] | None = None,
) -> dict[str, pd.DataFrame]:
    """Calcule scores de compétences, de blocs et de métiers à partir des réponses.

    free_texts : réponses en langage naturel (questions ouvertes + guidées)
    likert     : {CompetencyID: note de 1 à 5}
    checked    : CompetencyID des compétences cochées explicitement
    """
    competencies, jobs, comp_emb, job_emb = reference()
    likert = likert or {}
    checked = set(checked or [])

    # --- 1. Similarité sémantique réponses <-> compétences -------------------------
    units = split_units(free_texts)
    if units:
        sim = encode([normalize(u) for u in units]) @ comp_emb.T  # matrice unités x compétences
        raw = sim.max(axis=0)  # meilleure preuve pour chaque compétence
        best = sim.argmax(axis=0)  # unité de texte responsable du score
    else:
        raw = np.zeros(len(competencies))
        best = np.full(len(competencies), -1)

    semantic = calibrate(raw)

    # --- 2. Fusion avec le déclaratif (Likert 1-5, cases cochées) ------------------
    # Likert 1-5 ramene dans [0, 1] : (note - 1) / 4 ; une case cochee vaut 1.
    declared = np.array(
        [
            (likert[cid] - 1) / 4 if cid in likert else (1.0 if cid in checked else 0.0)
            for cid in competencies.CompetencyID
        ]
    )
    score = np.maximum(semantic, DECLARED_WEIGHT * declared)

    comp = competencies.assign(
        raw=raw,
        semantic=semantic,
        declared=declared,
        score=score,
        evidence=[units[i] if i >= 0 else "" for i in best],
    )

    # --- 3. Agrégation par bloc de compétences (diagramme radar) -------------------
    blocks = (
        comp.groupby(["BlockID", "BlockName"], sort=False)["score"]
        .mean()
        .reset_index()
        .rename(columns={"score": "score_bloc"})
        .sort_values("score_bloc", ascending=False)
    )

    # --- 4. Score d'affinité par métier -------------------------------------------
    profile = " ".join(normalize(t) for t in free_texts)
    profile_emb = encode([profile]) if profile else None
    by_id = comp.set_index("CompetencyID")

    rows = []
    for i, job in enumerate(jobs.itertuples(index=False)):
        required = job.RequiredCompetencies.split(";")
        detail = by_id.loc[required]
        coverage = float(detail.score.mean())
        desc_sim = float(calibrate(profile_emb[0] @ job_emb[i])) if profile_emb is not None else 0.0
        rows.append(
            {
                "JobID": job.JobID,
                "JobTitle": job.JobTitle,
                "Seniority": job.Seniority,
                "Affinity": W_COVERAGE * coverage + W_DESC * desc_sim,
                "Coverage": coverage,
                "DescriptionSimilarity": desc_sim,
                "Strengths": detail.sort_values("score", ascending=False).head(3),
                "Gaps": detail[detail.score < TAU].sort_values("score"),
            }
        )

    results = pd.DataFrame(rows).sort_values("Affinity", ascending=False).reset_index(drop=True)
    results["Explanation"] = results.apply(explain, axis=1)
    return {"competencies": comp, "blocks": blocks, "jobs": results, "units": units}


def explain(row: pd.Series) -> str:
    """Explication par template : aucune boîte noire, uniquement les scores du moteur."""
    strengths = ", ".join(f"{c.Competency} ({c.score:.0%})" for c in row.Strengths.itertuples())
    gaps = ", ".join(c.Competency for c in row.Gaps.itertuples()) or "aucun écart majeur"
    return (
        f"Affinité {row.Affinity:.0%} — couverture des compétences requises {row.Coverage:.0%}, "
        f"proximité avec la description du poste {row.DescriptionSimilarity:.0%}. "
        f"Points forts : {strengths}. À renforcer : {gaps}."
    )


def summary(result: dict) -> str:
    """Synthèse courte du profil utilisateur (blocs forts / faibles)."""
    blocks = result["blocks"]
    strong = ", ".join(blocks.head(2).BlockName)
    weak = ", ".join(blocks.tail(2).BlockName)
    return f"Profil orienté {strong}. Axes de progression : {weak}."


@lru_cache(maxsize=1)
def growth_actions() -> pd.DataFrame:
    """Actions concrètes par compétence (data/growth_actions.csv)."""
    return pd.read_csv(DATA_DIR / "growth_actions.csv").set_index("CompetencyID")


def growth_plan(result: dict, job_id: str, top_k: int = 5) -> dict:
    """Compétences à travailler pour un métier cible, triées par gain d'affinité.

    Le gain est exact, pas une heuristique : la couverture est une moyenne, donc faire
    passer la compétence c à 1.0 augmente l'affinité de W_COVERAGE * (1 - C(c)) / |R(j)|.
    La projection suppose le niveau cible atteint sur les `top_k` compétences retenues.
    """
    competencies, jobs, *_ = reference()
    job = jobs.set_index("JobID").loc[job_id]
    required = job.RequiredCompetencies.split(";")
    current = float(result["jobs"].set_index("JobID").loc[job_id, "Affinity"])

    rows = pd.DataFrame(
        {
            "Competency": competencies.set_index("CompetencyID").loc[required, "Competency"],
            "BlockName": competencies.set_index("CompetencyID").loc[required, "BlockName"],
            "score": result["competencies"].set_index("CompetencyID").loc[required, "score"],
        }
    )
    rows["gap"] = (1 - rows.score).clip(0, 1)
    rows["gain"] = W_COVERAGE * rows.gap / len(required)
    rows["statut"] = np.select(
        [rows.score >= 0.8, rows.score >= TAU],
        ["acquis", "à consolider"],
        default="à acquérir",
    )
    rows = rows.join(growth_actions(), how="left").sort_values("gain", ascending=False)

    projected = min(1.0, current + float(rows.head(top_k).gain.sum()))
    return {"job": job.JobTitle, "current": current, "projected": projected, "rows": rows}


def plan_text(plan: dict) -> str:
    """Repli déterministe : même contenu que le LLM, sans LLM."""
    top = plan["rows"].head(3)
    today = " · ".join(f"{r.Competency} (score actuel {r.score:.0%})" for r in top.itertuples())
    actions = "; ".join(r.Action for r in top.itertuples())
    return (
        f"Pour viser {plan['job']} : affinité actuelle {plan['current']:.0%}, projetée "
        f"{plan['projected']:.0%} si les compétences prioritaires sont acquises. "
        f"Priorités : {today}. Plan concret : {actions}"
    )


# Personas de référence : le métier attendu est connu à l'avance (test + démo).
PERSONAS = [
    (
        "Analyste junior",
        [
            "J'ai nettoyé des données clients dans Excel et avec pandas : doublons, valeurs manquantes, formats de dates.",
            "J'écris des requêtes SQL pour sortir le reporting mensuel et je construis des dashboards Power BI pour l'équipe marketing.",
        ],
        {"C04": 3, "C06": 3, "C26": 4},
        [],
        {"J01", "J06", "J08"},
    ),
    (
        "NLP / ML",
        [
            "J'ai entraîné des modèles de classification de textes avec des transformers de Hugging Face et je les ai évalués en validation croisée.",
            "J'ai construit un moteur de recherche sémantique avec SBERT et FAISS, puis je l'ai exposé via une API FastAPI dans Docker.",
        ],
        {"C04": 4, "C13": 4},
        ["C01"],
        {"J04", "J03"},
    ),
    (
        "Pilotage de projet",
        [
            "Je coordonne une équipe de cinq personnes, je planifie les jalons et j'anime les points d'avancement chaque semaine.",
            "Je présente les résultats au comité de direction et je rédige les comptes rendus et le rapport de fin de projet.",
        ],
        {"C30": 5, "C28": 4},
        [],
        {"J07"},
    ),
]


if __name__ == "__main__":
    # Vérification de bout en bout sur les personas : le top-1 doit tomber dans le métier attendu.
    for name, texts, likert, checked, expected in PERSONAS:
        res = analyze(texts, likert, checked)
        top3 = res["jobs"].head(3)
        predicted = top3.JobID.iloc[0]
        print(f"{name:20s} -> {top3.JobTitle.iloc[0]:18s} ({top3.Affinity.iloc[0]:.0%})")
        print("   top 3 :", ", ".join(f"{r.JobTitle} {r.Affinity:.0%}" for r in top3.itertuples()))
        assert predicted in expected, f"{name} : attendu {expected}, obtenu {predicted}"
    # Contre-exemple : un profil hors champ doit rester bas, sinon le score ne discrimine rien.
    off_topic = analyze(["J'ai fait du marketing digital, animé les réseaux sociaux et géré des campagnes publicitaires."])
    print(f"{'Hors champ':20s} -> {off_topic['jobs'].JobTitle.iloc[0]:18s} ({off_topic['jobs'].Affinity.iloc[0]:.0%})")
    assert off_topic["jobs"].Affinity.iloc[0] < 0.6, "score trop eleve sur un profil hors champ"
    print("OK - moteur semantique et scoring valides sur les personas.")

    # Plan de progression : la projection doit etre exactement la somme des gains.
    res = analyze(PERSONAS[0][1], PERSONAS[0][2], PERSONAS[0][3])
    plan = growth_plan(res, "J02")  # passer d'Analyste Junior a Data Scientist
    assert np.isclose(float(plan["rows"].gain.sum()), W_COVERAGE * float(plan["rows"].gap.mean()))
    assert plan["rows"].gain.is_monotonic_decreasing
    assert np.isclose(plan["projected"], min(1.0, plan["current"] + plan["rows"].gain.head(5).sum()))
    print(f"\nPlan vers {plan['job']} : {plan['current']:.0%} -> {plan['projected']:.0%}")
    for r in plan["rows"].head(3).itertuples():
        print(f"   +{r.gain:.0%}  {r.Competency:35s} [{r.statut}]  {r.Action[:50]}")
    print("\n" + plan_text(plan))
