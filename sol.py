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

## Avant / après repondération

![Fairness avant après](figures_presentation/fig02_fairness_avant_apres.png)

- **DP ratio** : LR 0,686 → 0,749 ; SVM 0,701 → 0,766.
- **EOd** : LR 0,081 → 0,054 ; SVM 0,075 → 0,045.
- La repondération comble environ **un cinquième** de l'écart de parité et réduit l'écart d'equalized odds d'environ **un tiers**.
- **Aucun modèle n'atteint 0,80** : la correction est réelle, mais pas suffisante.
- L'AUC ne baisse que de 0,002 : le coût en performance globale est faible.

---

## SHAP global : ce que le modèle regarde

![SHAP global](figures_presentation/fig03_shap_global.png)

- Les variables dominantes sont **`ratio_pret_revenu`**, **`log_montant_pret`**, **`objet_pret`**, **`log_revenu`**.
- Les variables de logement du tract (`population_tract`, `nb_logements_*`) apparaissent plus bas, mais sont bien présentes.
- Le classement est **très stable** entre LR et SVM, et entre les versions avec et sans repondération.
- Top-3 SHAP sur le dossier refusé : `ratio_pret_revenu`, `objet_pret`, `log_revenu`.

---

## SHAP beeswarm : le sens des contributions

<img src="figures_presentation/fig04a_shap_beeswarm_lr_sans.png" width="49%">
<img src="figures_presentation/fig04b_shap_beeswarm_lr_reponderation.png" width="49%">

<img src="figures_presentation/fig04c_shap_beeswarm_svm_sans.png" width="49%">
<img src="figures_presentation/fig04d_shap_beeswarm_svm_reponderation.png" width="49%">

Chaque point est un dossier. La position donne la contribution de la variable au score ; la couleur donne la valeur de la variable. Les quatre modèles produisent des motifs très proches.

---

## Le modèle utilise-t-il le tract de la même façon pour tous ?

![SHAP par groupe](figures_presentation/fig05_shap_par_groupe.png)

- Importance moyenne absolue des variables, comparée entre dossiers Noirs et Blancs.
- Le **ratio prêt/revenu** pèse plus lourd pour les dossiers Noirs que pour les Blancs.
- Un écart marqué sur `part_minorites_tract` ou `revenu_tract_vs_metro` signalerait un usage différencié du contexte géographique.

---

## SHAP local : un dossier refusé

![Waterfall SHAP](figures_presentation/fig07_shap_waterfall.png)

Le **waterfall** décompose la prédiction d'un dossier : chaque barre pousse le score vers le refus ou vers l'accord. Il montre quelles variables expliquent **cette décision-là**, et pas seulement le modèle en moyenne.

---

## Contrefactuel : changer uniquement le tract

Même dossier refusé, on ne change que `part_minorites_tract` (10 % → 90 %), en gardant le revenu du tract fixe.

| Modèle | P(refus) tract 10 % | P(refus) tract 90 % | Effet |
|---|---:|---:|---:|
| LR sans correction | 0,376 | 0,411 | +3,5 pts |
| LR avec repondération | 0,384 | 0,368 | −1,6 pts |
| SVM sans correction | 0,352 | 0,387 | +3,5 pts |
| SVM avec repondération | 0,363 | 0,348 | −1,5 pts |

- L'effet individuel est **modeste**.
- La repondération **change même le signe** de l'effet.
- Ce n'est pas un effet causal : le contrefactuel ne change qu'une variable.

---

## SHAP local : les quatre modèles, deux dossiers

![SHAP local](figures_presentation/fig06_shap_local.png)

- À gauche : le dossier refusé (demandeur Noir, refusé).
- À droite : le dossier accordé le plus proche en revenu et montant (demandeur Blanc, accordé).
- Les profils sont proches, mais les variables de tract et l'objet du prêt diffèrent.
- Probabilités de refus (LR sans / LR avec / SVM sans / SVM avec) : cas refusé 0,415 / 0,366 / 0,392 / 0,347 ; cas accordé 0,150 / 0,169 / 0,159 / 0,178.

---

## LIME local : une autre lecture

![LIME local](figures_presentation/fig08_lime_local.png)

- **LIME** perturbe localement le dossier, réentraîne un modèle de substitution et produit des poids locaux.
- Top-3 LIME sur le dossier refusé : `type_bien`, `objet_pret`, `occupation_bien`.
- Top-3 SHAP : `ratio_pret_revenu`, `objet_pret`, `log_revenu`.
- Les deux méthodes ne partagent qu'**une variable sur trois** : ce n'est pas un bug, c'est une information sur la confiance à accorder à l'explication.

---

## Stabilité de LIME

![Stabilité LIME](figures_presentation/fig09_lime_stabilite.png)

| Modèle | Jaccard moyen | Écart-type |
|---|---:|---:|
| LR sans correction | 0,704 | 0,105 |
| LR avec repondération | 0,704 | 0,105 |
| SVM sans correction | 0,624 | 0,172 |
| SVM avec repondération | 0,624 | 0,172 |

- **Jaccard** : taille de l'intersection divisée par la taille de l'union du top-5, sur 10 répétitions.
- LIME est plus stable pour LR que pour SVM.
- Une explication locale doit être lue avec sa variabilité, pas comme une vérité unique.

---

## Accord SHAP / LIME

| Modèle | Overlap top-3 | Spearman |
|---|---:|---:|
| LR sans correction | 1 / 3 | 0,806 |
| LR avec repondération | 1 / 3 | 0,891 |
| SVM sans correction | 1 / 3 | 0,794 |
| SVM avec repondération | 1 / 3 | 0,794 |

- **Spearman** : corrélation de rang entre les poids des variables communes.
- SHAP est déterministe et additif ; LIME est local et instable.
- Un désaccord n'est pas un bug : il indique qu'il faut croiser les méthodes avant de conclure.

---

## Synthèse chiffrée

- **AUC quasi identique** pour les quatre modèles (0,722 à 0,724) et **Brier = 0,163**.
- **Meilleure AUC** : LR sans correction (0,724).
- **Meilleure parité** : SVM avec repondération (DP ratio 0,766).
- **Modèles atteignant DP ratio ≥ 0,80 : 0 / 4**.
- La repondération améliore la parité et l'equalized odds, avec un coût quasi nul en AUC.
- Le biais est **agrégé**, pas individuel : il apparaît dans les taux, pas dans une ligne de code.
- Le **proxy** (AUC 0,805) rend la « cécité » illusoire.
- **Expliquer n'est pas justifier** : une explication fidèle peut révéler un critère contestable.

---

## Défaut réel : Floride

- **MBA National Delinquency Survey, T2 2026** :
  - Floride : **4,76 %** d'impayés, **1,62 %** à 90 jours ou plus, **2,57 %** de *serious delinquency*.
  - États-Unis : 4,37 %, 1,43 % et 2,06 %.
- **Cotality, septembre 2026** : les prêts FHA floridiens affichent **6,36 %** de *serious delinquency* en mars 2026.
- Les données publiques floridiennes ne sont **pas ventilées par race**.

**Attention** : notre cible est le **refus de demande**, pas le **défaut de paiement**. Ces taux ne se comparent pas terme à terme avec nos 24,5 % de refus.

---

## Défaut réel : États-Unis, par groupe

| Source et période | Blanc | Noir | Hispanique |
|---|---:|---:|---:|
| CFPB, janv. 2022 : 60 jours + | 0,14 % | 0,32 % | 0,20 % |
| CFPB, janv. 2022 : en forbearance | 1,08 % | 3,00 % | 1,70 % |
| Philadelphia Fed, 2022 : *past due* | 2,8 % | 6,8 % | 4,4 % |
| An, Cordell, Geng & Lee, 2019 | 1,3 % | 6,9 % | — |
| An et al., 2020 (Covid) | 0,5 % | 1,9 % | — |

- Le taux de défaut des emprunteurs Noirs est **deux à cinq fois** celui des Blancs ; les Hispaniques se situent entre les deux.
- Bayer, Ferreira & Ross (2016) : l'écart persiste en 2009 **à score de crédit comparable**.
- García & Garriga (2026) : refus 2024 de **27,2 %** pour les Noirs contre **12,1 %** pour les Blancs.

---

## Sources

- Mortgage Bankers Association, *National Delinquency Survey, Q2 2026*, 13 août 2026 — [PDF](https://www.mba.org/docs/default-source/research-and-forecasts/members-only-research/nds-report-q226-summary.pdf)
- Cotality, « The mortgage breaks last », septembre 2026 — [article](https://www.cotality.com/au/insights/articles/the-mortgage-breaks-last)
- CFPB, *New Data on the Characteristics of Mortgage Borrowers During the COVID-19 Pandemic*, mars 2022 — [PDF](https://files.consumerfinance.gov/f/documents/cfpb_characteristics-of-mortgage-borrowers-during-covid-19-pandemic_report_2022-03.pdf)
- Federal Reserve Bank of Philadelphia, *Tracking Resolutions of Mortgage Forbearances and Delinquencies*, août 2022 — [PDF](https://www.philadelphiafed.org/-/media/frbp/assets/consumer-finance/reports/22-07-tracking-resolutions-of-mortgage-forbearances-and-delinquencies.pdf)
- An, Cordell, Geng & Lee, *Mortgage Market Inequality: Effects of COVID-19 Loss Mitigation Programs*, 2022 — [PDF](https://www.philadelphiafed.org/-/media/frbp/assets/working-papers/2022/wp21-09r.pdf)
- Bayer, Ferreira & Ross, « The Vulnerability of Minority Homeowners in the Housing Boom and Bust », *American Economic Journal: Economic Policy*, 2016 — [DOI](https://doi.org/10.1257/pol.20140024)
- García & Garriga, « Mortgage Market Inequality », *Federal Reserve Bank of St. Louis Review*, 2026 — [DOI](https://doi.org/10.20955/r.2026.05)

---

## Limites

- Le modèle ne mesure **pas la discrimination causale** : la cible encode des décisions humaines passées.
- Il ne dispose **pas des variables de risque** (score de crédit, DTI, LTV, garanties).
- Il ne teste **pas l'âge** (non collecté par HMDA) ni les situations de handicap.
- Le split groupé réduit la fuite géographique, mais les données restent une photographie de la Floride en 2017.
- Le seuil de refus est calé sur le taux du train, pas sur une politique de crédit réelle.

---

## Mini model card

| Élément | Contenu |
|---|---|
| Usage prévu | Audit pédagogique des biais d'un modèle de décision de crédit. |
| Usage interdit | Toute décision réelle d'octroi ou de refus de crédit. |
| Données | HMDA 2017 Floride, 638 267 décisions, 18 variables → 104 colonnes one-hot. |
| Cible | Refus (`action_taken = 3`) vs accordé / approuvé non accepté. |
| Groupes audités | Noir vs Blanc (principal), homme vs femme, hispanique vs non hispanique. |
| Métriques | AUC, F1, Brier, DP ratio/diff, equal opportunity, equalized odds. |
| Mitigation | Reweighing (pré-traitement), appliqué uniquement au train. |
| Explications | SHAP linéaire exact, LIME local avec test de stabilité. |
| Limites | Pas de variables de risque, biais de label, Floride 2017, pas de causalité. |

---

## Recommandations et conformité

**Recommandations**

1. Ne pas déployer un modèle sans les variables de risque réelles.
2. Publier les métriques par groupe et suivre le DP ratio en production.
3. Documenter le choix du critère (DP vs EO), qui est normatif.
4. Traiter les explications comme un audit, pas comme un certificat.
5. Prévoir un recours humain et des motifs spécifiques de refus.

**Textes à mentionner**

- **ECOA / Regulation B** : notification des motifs de refus, interdiction de discrimination.
- **Fair Housing Act** : logement, y compris le crédit immobilier.
- **RGPD art. 22** : décision automatisée et droit à une explication.
- **AI Act, annexe III 5(b)** : le scoring de crédit est classé haut risque.

---

## Glossaire (1/3) — données et modèles

| Terme | Définition |
|---|---|
| **HMDA** | *Home Mortgage Disclosure Act* : loi américaine imposant la publication des données de crédit immobilier. |
| **LR** | *Logistic Regression* : régression logistique, modèle linéaire probabiliste. |
| **SVM** | *Support Vector Machine* : ici, SVM linéaire qui sépare les classes par une marge maximale. |
| **SVM calibré** | SVM suivi d'une **calibration de Platt** (sigmoïde) pour produire des probabilités. |
| **Race-blind** | Modèle entraîné sans utiliser la race comme variable d'entrée. |
| **Proxy** | Variable corrélée à un attribut protégé (ici, le tract ou le revenu peuvent transporter la race). |
| **One-hot** | Encodage d'une variable catégorielle en colonnes binaires. |
| **Reweighing** | Repondération de Kamiran-Calders : pondérer les observations pour rendre classe et groupe indépendants. |
| **Tract de recensement** | Découpage géographique stable d'environ 1 200 à 8 000 habitants. |
| **Redlining** | Pratique de discrimination géographique, historiquement liée à la ségrégation urbaine. |
| **FHA (prêt)** | *Federal Housing Administration* : assurance publique américaine de prêts hypothécaires. |
| **MBA** | *Mortgage Bankers Association* : association professionnelle américaine des prêteurs immobiliers. |
| **CFPB** | *Consumer Financial Protection Bureau* : autorité américaine de protection des consommateurs financiers. |
| **Forbearance** | Suspension temporaire des paiements accordée à un emprunteur en difficulté. |
| **Serious delinquency** | Prêt accusant 90 jours de retard ou plus, ou en saisie. |
| **Past due** | Prêt impayé (au moins un paiement manqué). |

---

## Glossaire (2/3) — métriques

| Terme | Définition |
|---|---|
| **AUC** | *Area Under the ROC Curve* : probabilité qu'un refus tiré au hasard soit mieux classé qu'un accord ; 1 = parfait, 0,5 = hasard. |
| **F1** | Moyenne harmonique de la précision et du rappel. |
| **Brier** | Erreur quadratique moyenne entre probabilité prédite et résultat observé ; plus bas = mieux. |
| **DP** | *Demographic Parity* : même taux de décision favorable entre groupes. |
| **DP ratio** | min(taux) / max(taux) ; 1 = parité parfaite ; seuil usuel 0,80. |
| **DP diff** | Écart absolu de taux entre deux groupes. |
| **EOd** | *Equalized Odds* : mêmes taux d'erreur (TPR et FPR) entre groupes. |
| **EOpp** | *Equal Opportunity* : même TPR entre groupes. |
| **TPR** | *True Positive Rate* : vrais refus correctement identifiés / tous les vrais refus. |
| **FPR** | *False Positive Rate* : accords classés à tort comme refus / tous les accords. |
| **IC** | Intervalle de confiance ; ici, méthode de Wilson ou bootstrap. |

---

## Glossaire (3/3) — explications et droit

| Terme | Définition |
|---|---|
| **SHAP** | *SHapley Additive exPlanations* : décomposition additive de la prédiction par variable. |
| **LIME** | *Local Interpretable Model-agnostic Explanations* : explication locale par un modèle de substitution. |
| **Waterfall** | Graphique SHAP qui empile les contributions d'un dossier, du score de base à la prédiction finale. |
| **Beeswarm** | Graphique SHAP qui montre la dispersion des contributions sur de nombreux dossiers. |
| **Jaccard** | Similarité entre deux ensembles : intersection / union. |
| **Spearman** | Corrélation de rang entre deux classements. |
| **Contrefactuel** | Même dossier dont on modifie une seule variable pour observer l'effet. |
| **DTI** | *Debt-to-Income* : ratio dette/revenu. |
| **LTV** | *Loan-to-Value* : montant du prêt / valeur du bien. |
| **ECOA / Reg B** | *Equal Credit Opportunity Act* et son règlement d'application : interdiction de discrimination et motifs de refus. |
| **RGPD art. 22** | Droit de ne pas faire l'objet d'une décision entièrement automatisée sans explication. |
| **AI Act, annexe III 5(b)** | Classement du scoring de crédit comme système d'IA à haut risque. |

---

## Conclusion

- Le biais existe **dans les taux**, pas dans une ligne de code.
- Les **proxys** (tract, revenu) rendent la race reconstruisible : AUC 0,805.
- La **repondération** améliore la parité (DP ratio 0,686 → 0,749 pour LR ; 0,701 → 0,766 pour SVM) sans dégrader l'AUC.
- Mais **aucun modèle n'atteint 0,80** : la correction est réelle, pas suffisante.
- **SHAP et LIME** ne racontent pas la même histoire : croiser les explications.
- Le modèle est un **objet d'audit**, pas un outil de production.
