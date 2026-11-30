"""Client LLM optionnel via OmniRoute (endpoint compatible OpenAI).

Le LLM ne calcule rien : il reformule en français le plan déjà produit par
engine.growth_plan(). Toute panne (OmniRoute éteint, quota épuisé, modèle absent)
retombe sur le texte déterministe engine.plan_text().

Configuration : .streamlit/secrets.toml

    [omniroute]
    base_url = "http://localhost:20128/v1"
    api_key  = "..."
    model    = "auto"

ou les variables d'environnement OMNIROUTE_BASE_URL / OMNIROUTE_API_KEY / OMNIROUTE_MODEL.
"""

from __future__ import annotations

import json
import os

import requests

DEFAULT_BASE_URL = "http://localhost:20128/v1"
DEFAULT_MODEL = "auto"
TIMEOUT = 20

SYSTEM = (
    "Tu rédiges un plan de progression professionnelle en français à partir de données "
    "déjà calculées par un moteur NLP. Règles strictes : ne cite que les compétences "
    "fournies, n'invente aucun score, aucune expérience, aucune ressource ni aucun délai. "
    "120 mots maximum, ton direct, deux paragraphes, pas de titres ni de listes à puces."
)


def settings() -> tuple[str, str, str]:
    """(base_url, api_key, model) — secrets Streamlit d'abord, puis l'environnement."""
    try:
        import streamlit as st

        conf = st.secrets.get("omniroute", {})
    except Exception:  # hors runtime Streamlit, ou fichier de secrets absent
        conf = {}
    base = conf.get("base_url") or os.getenv("OMNIROUTE_BASE_URL", DEFAULT_BASE_URL)
    key = conf.get("api_key") or os.getenv("OMNIROUTE_API_KEY", "")
    model = conf.get("model") or os.getenv("OMNIROUTE_MODEL", DEFAULT_MODEL)
    return base.rstrip("/"), key, model


def available() -> bool:
    """Vrai si OmniRoute répond sur /models (quelques secondes de timeout)."""
    base, key, _ = settings()
    try:
        response = requests.get(f"{base}/models", headers={"Authorization": f"Bearer {key}"}, timeout=3)
        return response.ok
    except requests.RequestException:
        return False


def payload(plan: dict, summary: str) -> dict:
    """Tout ce que le LLM a le droit de savoir — et rien de plus."""
    return {
        "profil": summary,
        "metier_vise": plan["job"],
        "affinite_actuelle": round(plan["current"], 3),
        "affinite_projetee": round(plan["projected"], 3),
        "competences": [
            {
                "nom": row.Competency,
                "bloc": row.BlockName,
                "score": round(row.score, 3),
                "gain": round(row.gain, 3),
                "statut": row.statut,
                "action": row.Action,
            }
            for row in plan["rows"].head(5).itertuples()
        ],
    }


def _invented(text: str, allowed: set[str]) -> list[str]:
    """Noms de compétences cités par le LLM mais absents du plan fourni."""
    import engine

    competencies, *_ = engine.reference()
    return [name for name in competencies.Competency if name in text and name not in allowed][:3]


def narrate(plan: dict, summary: str) -> tuple[str | None, str]:
    """(texte, source). texte=None si le LLM est indisponible ou hors cadre."""
    base, key, model = settings()
    data = payload(plan, summary)
    try:
        response = requests.post(
            f"{base}/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "temperature": 0.3,
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
                ],
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        text = response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:  # OmniRoute éteint, quota épuisé, modèle introuvable...
        return None, f"LLM indisponible ({type(exc).__name__})"

    if not text:
        return None, "réponse vide"
    invented = _invented(text, {c["nom"] for c in data["competences"]})
    if invented:
        return None, f"réponse rejetée (compétences hors plan : {', '.join(invented)})"
    return text, "omniroute"
