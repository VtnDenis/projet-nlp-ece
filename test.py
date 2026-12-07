# Crédit immobilier en Floride (HMDA 2017)

## Biais, mitigation et explications

Projet d'éthique de l'IA — support de présentation

> Chaque bloc séparé par `---` peut être utilisé comme une slide (Marp, Reveal, etc.).
> Toutes les figures sont issues des sorties du notebook `HMDA_2017_FL_ethique.ipynb`.

---

## Le problème

- **855 728 demandes** de crédit immobilier en Floride en 2017 (HMDA).
- On ne modélise que les **décisions effectives** : accordé, approuvé non accepté ou refusé.
- **638 267 dossiers** retenus, dont **24,5 % de refus**.
- Le modèle ne prédit **pas la solvabilité** : il reproduit la décision passée de prêteurs.
- Un modèle « race-blind » (sans la race en entrée) n'est pas automatiquement équitable.

---

## Données et périmètre

| Élément | Contenu |
|---|---|
| Source | HMDA 2017, Floride |
| Cible | Refus (`action_taken = 3`) vs accordé / approuvé non accepté |
| Variables | 18 variables : 9 numériques, 9 catégorielles |
| Après encodage | 104 colonnes one-hot |
| Attributs protégés | Race, ethnie, sexe — **jamais en entrée** |
| Modèles | Régression logistique (LR) et SVM linéaire |
| Versions | Sans correction / avec repondération |
| Explications | SHAP et LIME |

---

## Deux versions de chaque modèle

| Version | Définition |
|---|---|
| **Sans correction** | LR ou SVM entraîné sur les données telles quelles. |
| **Avec repondération** | Même modèle, mêmes variables, mais chaque observation est pondérée (Kamiran-Calders) pour rendre classe et groupe racial indépendants à l'entraînement. |

Les attributs protégés ne sont jamais des variables d'entrée : le biais passe par des **proxys** (tract, revenu, géographie).

---

## Audit : le refus n'est pas également réparti

![Audit de biais](figures_presentation/fig01_audit_biais.png)

- Taux global de refus : **24,5 %**.
- **Noir : 34,4 %** vs **Blanc : 21,9 %**, soit un ratio d'impact de **0,64** (taux Blanc / taux Noir).
- Le seuil réglementaire usuel est **0,80** (règle des 4/5).
- Autres groupes : Amérindien 39,9 %, Non renseigné 32,5 %, Pacifique 31,9 %, Asiatique 23,7 %.

---

## Ce que montre l'audit

- **(a) Refus par race** : l'écart Noir / Blanc est net et les intervalles de confiance ne se recouvrent pas.
- **(b) À revenu égal, l'écart persiste** : la courbe des demandeurs Noirs reste au-dessus de celle des Blancs à chaque quartile de revenu.
- **(c) Le tract porte une partie du signal** : le taux de refus augmente avec la part de population minoritaire dans le tract.
- **Sexe** : Femme 26,1 % vs Homme 22,7 % (ratio 1,152).
- **Ethnicité** : Hispanique 26,9 % vs Non hispanique 22,6 % (ratio 1,190).

---

## Motifs de refus : des profils différents

| Motif | Noir | Blanc |
|---|---:|---:|
| Non renseigné | 35,7 % | 34,2 % |
| Historique de crédit | 25,2 % | 18,0 % |
| Ratio dette/revenu | 19,5 % | 20,9 % |
| Garantie insuffisante | 8,0 % | 11,9 % |
| Dossier incomplet | 5,8 % | 9,0 % |
| Autre | 5,7 % | 5,9 % |

Lecture : l'historique de crédit est cité plus souvent pour les demandeurs Noirs ; la garantie insuffisante et le dossier incomplet plus souvent pour les Blancs.

---

## Test de « fairness through unawareness »

On entraîne un classifieur à reconnaître le groupe racial **à partir des seules variables autorisées** (tract, revenu, montant, agence…).

- Effectif du test : **60 000** dossiers.
- **AUC du classifieur de race : 0,805**.

Une AUC nettement supérieure à 0,5 signifie que les variables autorisées **encodent déjà l'information raciale**. Retirer la race ne suffit donc pas.

---

## Protocole : un split groupé par tract

- Un **tract de recensement** est un découpage géographique stable du Census Bureau : environ **1 200 à 8 000 habitants** (en pratique ~4 000).
- Il est plus fin que le comté et plus large que l'îlot.
- Les variables de tract (`part_minorites_tract`, `revenu_tract_vs_metro`, etc.) sont des agrégats socio-démographiques.
- Le tract est l'échelon utilisé pour tester le **redlining**.

**Split 70 / 15 / 15, groupé par tract** : aucun tract ne chevauche deux ensembles.

| Ensemble | Dossiers | Tracts | Taux de refus |
|---|---:|---:|---:|
| Entraînement | 444 053 | 2 027 | 0,245 |
| Validation | 107 087 | 435 | 0,242 |
| Test | 87 127 | 435 | 0,250 |

Le seuil est choisi sur la validation pour reproduire le taux de refus du train (≈ 24,5 %), puis appliqué au test.

---

## Métriques d'équité : de quoi parle-t-on ?

- **DP — Demographic Parity (parité démographique)** : même taux de décision favorable dans chaque groupe.
  - **DP ratio** = min(taux) / max(taux) ; vaut 1 si les taux sont égaux ; seuil usuel 0,80.
  - **DP diff** = |taux Noir − taux Blanc|, en points de pourcentage.
- **EOd — Equalized Odds (odds égaux)** : mêmes taux d'erreur (TPR et FPR) dans chaque groupe. Plus proche de 0 = mieux.
- **EOpp — Equal Opportunity (égalité des chances)** : même **TPR** (taux de vrais positifs) entre groupes.
- **TPR** : proportion de refus correctement identifiés parmi les vrais refus.
- **FPR** : proportion de dossiers accordés classés à tort comme refus.

DP et EOd mesurent des choses différentes : le choix du critère est un choix éthique et juridique.

---

## Résultats sur le test groupé

| Modèle | AUC | F1 | Brier | Refus Noir | Refus Blanc | DP ratio | EOd |
|---|---:|---:|---:|---:|---:|---:|---:|
| LR sans correction | 0,724 | 0,486 | 0,163 | 36,1 % | 24,8 % | 0,686 | 0,081 |
| LR avec repondération | 0,723 | 0,484 | 0,163 | 34,2 % | 25,6 % | 0,749 | 0,054 |
| SVM sans correction | 0,724 | 0,486 | 0,163 | 35,4 % | 24,8 % | 0,701 | 0,075 |
| SVM avec repondération | 0,722 | 0,484 | 0,163 | 33,5 % | 25,6 % | 0,766 | 0,045 |

- **AUC** : capacité de classement (1 = parfait, 0,5 = hasard).
- **F1** : compromis précision / rappel.
- **Brier** : erreur quadratique moyenne des probabilités (plus bas = mieux).

---
