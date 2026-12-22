# MediTrust — Roadmap

**Version :** 0.2 (approuvée le 22/11/2026 ; ordre des phases inchangé depuis)
**Règles :**
- Une phase n'est cochée « terminée » qu'avec une preuve vérifiable (fichier, sortie de test, JSON de run).
- Chaque transition de phase demande l'approbation d'Anasse.
- Les durées sont exprimées en sessions de travail, car la date de rendu n'est pas encore connue (D14).
- **Discipline du test** (protocole, §7) : dans chaque phase, les décisions sont gelées dans le registre de gel avant l'évaluation test correspondante. Aucun résultat test ne règle une phase ultérieure.

Ordre ajusté par rapport à la proposition initiale : l'adversarial (Phase 4) passe **avant** la calibration et l'explicabilité (Phase 5), car la température et le seuil doivent être ajustés sur le modèle final (cahier des charges, §11.3).

| Phase | Intitulé | Expériences | Thèmes | Difficulté | Sessions estimées |
|---|---|---|---|---|---|
| 0 | Recherche et validation des exigences | — | — | Faible | 1 |
| 1 | Environnement et exploration de PathMNIST | — | — | Faible | 1–2 |
| 2 | Baselines CNN et ViT | E1 | T4 (et test Q, K, V de T1) | Moyenne | 2–3 |
| 3 | Apprentissage fédéré | E2 | T10 | Moyenne à élevée | 2–3 |
| 4 | Robustesse adversariale | E4 | T11 | Élevée | 1–2 |
| 5 | Calibration, explicabilité et attention | E3, E6 | T9, T1 | Moyenne | 2 |
| 6 | Optimisation Edge | E5 | T12 | Moyenne à élevée | 1–2 |
| 7 | Application Gradio et évaluation finale | Tableau de bord | Tous | Faible à moyenne | 1–2 |
| 8 | Apprentissage continu (optionnel, sur go) | E7 | T13 | Moyenne | 1 |
| 9 | Rapport final et présentation | — | Tous | Moyenne | 2 |

---

## Phase 0 — Recherche et validation des exigences

**Objectif :** disposer de spécifications approuvées.
**Dépendances :** aucune.
**Livrables :** les 4 documents de `docs/`.
**Validation :** approbation explicite des décisions D1–D15 par Anasse (et la revue ChatGPT).

- [x] Inspection du répertoire (vide au démarrage, 21/11/2026)
- [x] Recherche documentaire et vérification des sources (dataset, modèles, méthodes, références)
- [x] Rédaction de `CAHIER_DES_CHARGES.md`, `PROTOCOLE_EXPERIMENTAL.md`, `ROADMAP.md`, `PROJECT_STATUS.md`
- [x] Première revue (Anasse et ChatGPT) : architecture acceptée sur le principe ; 5 corrections demandées et intégrées en v0.2 (évaluation fédérée, D6, discipline du test, budget, T4)
- [x] Approbation finale de la v0.2 (22/11/2026) : dépôt public, rendu en décembre 2026 (jour à confirmer), D6 accepté provisoirement avec la clarification « alerte, pas de rejet automatique » (v0.3)
- [ ] Confirmation par l'enseignant de la couverture de T4 sans CLIP/VLM (D15). Elle peut être obtenue en parallèle de la Phase 1, mais doit l'être avant la Phase 2

## Phase 1 — Environnement et exploration de PathMNIST

**Statut : TERMINÉE ET APPROUVÉE le 22/11/2026** (validée en local, puis sur Colab par Anasse : 14 tests réussis, partitions identiques aux fichiers versionnés).
**Objectif :** une base de code minimale, testée, qui charge les données et produit les partitions.
**Dépendances :** Phase 0 approuvée ; décision D12 (visibilité du dépôt) ; approbation de `git init` et de la création du dépôt.
**Livrables :** `requirements.txt`, `.gitignore`, README initial, `src/data.py`, `tests/`, `notebooks/01_data.ipynb`, `results/partitions/`.

- [x] Dépôt public `https://github.com/An4ss3/MediTrust` créé et poussé (commit `627e424`) ; un clone anonyme passe les tests
- [x] `requirements.txt` minimal (bornes inférieures). Versions exactes de Colab non vérifiées depuis le PC : à relever lors de l'exécution du notebook 01
- [x] Pas d'environnement PyTorch local (non nécessaire en Phase 1) ; seul `pytest` a été installé en local
- [x] `src/data.py` : téléchargement avec contrôle MD5, vérification des formes, des effectifs et des étiquettes, conversion en tenseur, augmentations tensorielles
- [x] Statistiques : effectifs par classe et par split, planche d'images par classe (`results/figures/`)
- [x] Partitions `IID` et `DIR05` (train et val), heatmaps, fichiers d'indices versionnés (`results/partitions/`)
- [x] Tests pytest : 13 réussis en local (dont les tests sur le vrai dataset) ; 1 test (prétraitement PyTorch) à exécuter sur Colab
- [x] Cellules du notebook 01 exécutées en local (hors chemin Colab)
- [x] Notebook 01 exécuté sur Colab depuis une session vierge (Anasse, 22/11/2026) : 14 tests réussis, hash `IID` et `DIR05` identiques

**Validation :** effectifs 89 996 / 10 004 / 7 180 et MD5 confirmés en local et sur Colab ; `pytest` vert en local et sur Colab ; partitions commitées et reproduites.

## Phase 2 — Baselines CNN et ViT (E1)

**Statut : TERMINÉE le 02/12/2026** (E1 entraîné, D3 → M = DEIT gelé avant le test, évaluation test unique des 6 runs gelés ; preuves `results/freeze.json`, `results/test_log.csv`, `results/E1_test_summary.json`). D15 reste en attente.
**Objectif :** comparer `R18` et `DEIT` en centralisé et choisir le modèle de pipeline M.
**Dépendances :** Phase 1 ; D15 confirmée (en attente : la préparation continue sans CLIP, la Phase 2 complète reste bloquée).
**Livrables :** `src/models.py`, `src/train.py`, `src/evaluate.py` (`metrics_from_stats`, verrou du test, registre de gel), `notebooks/02_baselines.ipynb`, `results/E1/`.

- [x] `MediTrustModel` (upsampling, normalisation, backbone timm) ; test du recalcul de l'attention Q, K, V contre timm (écart max < 1e-5, attention fusionnée ou non)
- [x] Boucle d'entraînement avec checkpoint et reprise ; test d'interruption volontaire (reprise identique à un run ininterrompu, sur CPU)
- [x] `evaluate_test` qui refuse tout run absent de `results/freeze.json` ; test pytest de ce refus
- [x] Export ONNX de test des deux modèles : parité ONNX Runtime/PyTorch < 1e-5 en local, sur tenseurs synthétiques
- [x] Métriques par statistiques suffisantes (`metrics_from_stats`) ; tests d'égalité fédéré/regroupé et contre-exemple macro-F1
- [x] Notebook 02 (modes `PILOT` par défaut, `LR_SEARCH`, `FULL_E1` verrouillé) ; exécution de contrôle sur CPU avec données réduites
- [x] Pilote GPU sur Colab (Anasse, T4, commit `63a25f6`) : R18 101,2 s/époque, 890 img/s, pic 3 285 Mo, checkpoint 85,4 Mo ; DEIT 119,2 s/époque, 755 img/s, pic 3 302 Mo, checkpoint 42,3 Mo ; validation 4,2–4,5 s ; reprise sur GPU fonctionnelle après correction
- [x] Revue du pilote (Anasse et ChatGPT, 22/11/2026)
- [x] Projection du budget mesuré : 7,50 h (M = R18) ou 8,28 h (M = DEIT), marge de 30 % incluse → **niveau N0 approuvé** (10 époques, 3 seeds, aucune réduction)
- [x] Recherche du lr (`LR_SEARCH`, Anasse, Colab, terminée le 29/11/2026 après un blocage temporaire du quota GPU) : 6 runs (3 lr × 2 modèles, 2 époques, seed 0, validation uniquement), runs à 0,01 du pilote réutilisés ; résultats revus par Anasse et ChatGPT (`P2-lr-search.json`)
- [x] Gel des lr selon la règle du protocole §4.1 : **R18 = 0,03** (macro-F1 0,991826 à 0,0002 de 0,01, donc départage par la NLL : 0,026286 contre 0,028167) ; **DEIT = 0,01** (macro-F1 0,986626, meilleure de plus de 0,001)
- [x] `FULL_E1` préparé : `FROZEN_LR = {"R18": 0.03, "DEIT": 0.01}` ; `CONFIRM_FULL_E1 = False` par défaut ; vérification à blanc des 6 identifiants et configurations
- [x] 6 runs E1 (2 modèles × 3 seeds × 10 époques), Colab, terminés le 30/11/2026 (≈ 1,844 h d'entraînement cumulé) ; 6 JSON revus par Anasse et ChatGPT (statut `complete`, 10 époques, aucune évaluation test)
- [x] Règle D3 appliquée sur la validation et **enregistrée le 30/11/2026 avant toute évaluation test** : écart de macro-F1 moyenne R18 − DEIT = 0,00106566 (0,107 point ≤ 1 point) → **M = DEIT**
- [x] Modes `E1_REPORT` (vérification, agrégats, CR3, D3, courbes, gel avec SHA-256 des checkpoints) et `E1_TEST` (évaluation test contrôlée) ajoutés au notebook 02 ; vérifiés à blanc sur données synthétiques
- [x] `E1_REPORT` sur Colab (Anasse, 02/12/2026) : CR3 réussi pour les 6 runs, D3 = DEIT recalculé, 6 SHA-256 de checkpoints ; résultats revus par Anasse et ChatGPT
- [x] `results/freeze.json` versionné sur GitHub (gel E1 public et daté, 02/12/2026)
- [x] Évaluation test E1 (`E1_TEST`, Colab, 02/12/2026 13:36, commit `152b464`) : 6 runs évalués une seule fois, SHA-256 des checkpoints identiques au gel, tous postérieurs au gel (00:04:56). Moyennes sur 3 seeds : R18 accuracy 0,9324, macro-F1 0,9098 ; DEIT accuracy 0,9558, macro-F1 0,9422 ; R18 − DEIT macro-F1 −0,0324, IC 95 % [−0,0379 ; −0,0266] (bootstrap apparié au niveau image, 1 000). D3 inchangé
- [x] Preuves versionnées : `results/test_log.csv`, `results/E1_test_summary.json` (logits et checkpoints restés sur Drive)

**Validation :** 6 JSON de runs ; registre de gel E1 daté et antérieur à la première ligne E1 de `test_log.csv` ; CR3 satisfait sur validation.
**Point d'approbation :** confirmation du modèle de pipeline M (**DEIT, approuvé le 30/11/2026**).

## Phase 3 — Apprentissage fédéré (E2)

**Statut : TERMINÉE le 04/12/2026** (11 runs entraînés, gel publié `cf59bf1`, évaluation test unique ; preuves `results/freeze.json`, `results/test_log.csv`, `results/E2_test_summary.json`).
**Objectif :** mesurer le coût de la décentralisation.
**Dépendances :** Phase 2 (M = DEIT, lr 0,01 gelé) ; partitions `IID_k4_s0` et `DIR05_k4_s0` ; `E2-CENT` = checkpoints `E1-DEIT-s{0,1,2}` réutilisés.
**Livrables :** `src/federated.py`, `notebooks/03_federated.ipynb`, `results/E2/`.

Étapes d'implémentation (dans cet ordre) :
- [x] Extraire de `fit()` la boucle d'une époque (`train_one_epoch`) sans changer son comportement (empreinte SHA-256 des poids d'un run CPU identique avant et après)
- [x] `src/federated.py` : `fedavg(states, n_k)` (moyenne pondérée des `state_dict`) ; `run_fedavg()` : 4 clients séquentiels, 1 époque locale, SGD réinitialisé à chaque round, lr cosinus constant par round (même schedule que E1 : 10 rounds = 10 époques), générateur par (seed, round, client), checkpoint et reprise par round, JSON par run
- [x] Évaluation fédérée par statistiques suffisantes (protocole, §1.3) sur les validations locales, métriques par client ; coût de communication (2 × K × taille du modèle par round) journalisé
- [x] Tests (`tests/test_federated.py`, 8 tests) : agrégation FedAvg exacte ; isolement des clients (seuls leurs indices sont lus) ; validation fédérée égale à la validation regroupée ; avec K = 1 et 1 round, `run_fedavg` reproduit `fit()` à l'identique ; reprise par round identique à un run ininterrompu ; reprise refusée si la partition ou la configuration change. (Avec K = 1 sur plusieurs rounds, l'équivalence n'est pas attendue : le momentum est réinitialisé à chaque round, comme le prévoit FedAvg.)
- [x] Notebook 03 préparé (mode `PILOT` par défaut : 1 round sur `DIR05`, run `PILOT-E2-DIR05-s0` ; `FULL_E2` verrouillé par `CONFIRM_FULL_E2`) ; exécution à blanc sur CPU avec données synthétiques
- [x] Pilote GPU d'un round (Anasse, T4, commit `81f468a`, 02/12/2026) : round 117,9 s (entraînement local 112,7 s, soit 798 img/s ; agrégation 0,03 s ; validation fédérée 5,1 s), pic 3 390 Mio, 176,8 Mo communiqués par round ; projection E2 2,61 h brute, 3,40 h avec marge (N0 : 2,74 h brute). Revue du pilote : à approuver
- [x] Pilote revu et `FULL_E2` approuvé
- [x] `FULL_E2` sur Colab T4 (Anasse, terminé le 03/12/2026, ≈ 2,597 h d'entraînement) : 11 runs `complete` (`E2-DIR05-s{0,1,2}`, `E2-IID-s{0,1,2}` à 10 rounds, `E2-ABL-DIR05-e2r5` à 5 × 2, `E2-LOCAL-DIR05-c{0..3}` à 10 époques) ; reprise de `E2-DIR05-s2` au round 4 ; incident AUROC de c2 corrigé (`eb6f480`) ; 11 JSON vérifiés par Kiro (configurations, hash de partition, rounds, schedule, communication)
- [x] Modes `E2_REPORT` (CPU : vérification, agrégats, dispersion par client, macro-F1 locale sur classes présentes, courbes, gel avec SHA-256) et `E2_TEST` (verrouillé ; gel GitHub, hash des checkpoints et des logits E1, accès unique ; CENT = logits test E1 gelés, sans réévaluer E1 ; bootstraps CENT−IID, CENT−DIR05, IID−DIR05, DIR05−LOCAL) ajoutés au notebook 03 ; vérifiés à blanc
- [x] `E2_REPORT` sur Colab (Anasse, 03/12/2026 15:22) ; `results/freeze.json` publié avec 18 entrées (6 E1 inchangées, 11 E2, `E2-comparison`)
- [x] Courbes de convergence, métriques par client, volume communiqué (`E2_REPORT`)
- [x] Évaluation test E2 (`E2_TEST`, Colab, 04/12/2026 10:09, commit `cf59bf1`) : 11 runs évalués une fois, SHA-256 identiques au gel publié ; CENT repris des logits E1 gelés. Macro-F1 moyenne : CENT 0,9422 ; IID 0,9470 ; DIR05 0,9490 ; LOCAL 0,8980 ; ABL 0,9535 (1 seed). Bootstrap apparié au niveau image : CENT−IID −0,0048 [−0,0080 ; −0,0016] ; CENT−DIR05 −0,0068 [−0,0102 ; −0,0035] ; IID−DIR05 −0,0020 [−0,0040 ; +0,0002] ; DIR05−LOCAL +0,0510 [+0,0476 ; +0,0544]
- [x] Preuves versionnées : `results/test_log.csv` (17 lignes : 6 E1 inchangées + 11 E2), `results/E2_test_summary.json` (logits restés sur Drive)

**Validation :** tous les JSON E2 ; tests verts ; tableau comparatif avec IC.

## Phase 4 — Robustesse adversariale (E4)

**Objectif :** mesurer la vulnérabilité et durcir M_FL.
**Statut : TERMINÉE le 08/12/2026** (M* = M_FL = `E2-DIR05-s0` par D6 ; preuves `results/freeze.json`, `results/E4_validation_summary.json`, `results/E4_test_summary.json`, `results/test_log.csv`).
**Dépendances :** Phase 3 (M_FL = `E2-DIR05-s0`, checkpoint gelé `366eade6…` ; partition `DIR05` ; protocole FL) ; seuils D6 **approuvés le 04/12/2026** (2 et 5 points).

Étapes d'implémentation proposées (à approuver) :
- [x] `src/robustness.py` : `fgsm`, `pgd` (L∞, projection sur la boule ε et sur [0, 1], départ aléatoire, restarts, pire cas par image), `fgsm_rs` et sa transformation de batch (AMP avec perte mise à l'échelle), `evaluate_attacks` (FP32, mode eval, graine d'attaque 0, statistiques fédérées), contrôles d'alerte, règle D6, `evaluate_test_attacks` (verrou partagé, configuration d'attaque gelée)
- [x] `train_one_epoch(batch_transform=...)` et `run_fedavg(adv=...)` : entraînement FGSM-RS optionnel, suivi PGD-10 à 4/255 sur 1 000 images de validation par round (FP32), `best_pgd.pt` ; chemin propre inchangé (empreintes SHA-256 des poids identiques avant/après ; anciens checkpoints sans clé `adv` acceptés)
- [x] Verrou du test factorisé (`check_test_access`, `append_test_log`) ; `evaluate_test` inchangé fonctionnellement
- [x] Tests : `tests/test_robustness.py` (17) ; total 67 réussis, 1 ignoré (GPU)
- [x] Notebook 04 : `PILOT` par défaut (1 round FGSM-RS + débit des attaques FP32 + projection), `FULL_E4` et `E4_TEST` verrouillés, `E4_REPORT` (D6, gel) ; exécution à blanc des 4 modes sur CPU avec données synthétiques
- [x] Pilote GPU (Anasse, T4, commit `73b7033`, 05/12/2026) : round FGSM-RS 269,8 s (entraînement 230,9 s, ≈ 2,05 × un round propre ; suivi PGD 34,1 s), pic 4 919 Mo ; attaques FP32 289 gradients d'image/s ; projection E4 2,17 h brute, 2,82 h avec marge ; PGD renforcé 6,24 h (non approuvé). Revue : macro-F1 de validation après le round 1 = 0,441 (propre 0,914 en E2), examinée ; aucun défaut trouvé (voir `PROJECT_STATUS.md`)
- [x] Après le pilote : garde NaN des gradients d'entrée en AMP, règle d'effondrement pré-enregistrée dans le code (`select_at_checkpoint`), champ `experiment` des runs adversariaux corrigé ; 70 tests réussis, 1 ignoré
- [x] `FULL_E4` (`E4-FLAT-DIR05-s0`, Colab T4, 05/12/2026, commit `109ff34`, sans reprise) : 10 rounds, entraînement 2 478 s, pic 4 940 Mo ; validation propre accuracy 0,8995, macro-F1 0,9024 ; suivi PGD-10@4 0,699 (max 0,701 au round 9). Vérifié par Kiro (configuration, partition, schedule, historique). Règle d'effondrement : baisse 0,2 point ≤ 5 → `last.pt`
- [x] Revue avant `E4_REPORT` : D6 comparable et déjà déterminé par le critère propre (perte 9,12 points > 2 → M* = M_FL) ; purge des modules `src` avant import dans le notebook 04 (cause du champ `experiment` = « E2 ») ; PGD renforcé sauté si le critère propre échoue déjà ; contrôles d'intégrité du checkpoint
- [x] `E4_REPORT` sur Colab GPU (gel écrit le 05/12/2026 02:48:40 ; réexécution idempotente le 06/12/2026 21:59:26, entrées identiques), commit `31f36c7` : checkpoint `last.pt` (baisse 0,2 point) ; validation PGD-10@4 M_FL 0,000, M_FL-AT 0,673 ; D6 : perte propre 9,12 points (échec) et gain PGD 67,3 points (succès) → **M* = M_FL = `E2-DIR05-s0`** ; aucune alerte
- [x] Gel E4 publié (`results/freeze.json`, 24 entrées : 18 E1/E2 inchangées + 6 E4) et `results/E4_validation_summary.json` versionné, avant tout accès test E4
- [x] `E4_TEST` : test propre de M_FL-AT journalisé le 06/12/2026 22:31 (accuracy 0,8876, macro-F1 0,8469, AUROC 0,9905 ; seules métriques conservées après l'interruption, non recalculées) ; reprise le 08/12/2026 (commit `fef8ecc`) des 4 évaluations d'attaque, une fois chacune. Test, PGD-10@4 : M_FL 0,000, M_FL-AT 0,642 ; FGSM@4 : M_FL 0,339, M_FL-AT 0,668, E1-R18 0,328, E1-DEIT 0,395. Journal : 22 lignes uniques
- [x] Preuves versionnées : `results/E4_test_summary.json`, `results/test_log.csv` (fichiers par run sur Drive)
**Livrables :** `src/robustness.py`, `notebooks/04_robustness.ipynb`, `results/E4/`.

- [x] FGSM, PGD et FGSM-RS dans l'espace 64×64 [0, 1] ; tests des bornes (‖δ‖∞ ≤ ε, image dans [0, 1]) (réalisé : voir les étapes ci-dessus)
- [x] Entraînement `E4-FLAT-DIR05-s0` avec suivi PGD sur la validation (réalisé : voir les étapes ci-dessus)
- [x] Évaluations sur la validation complète (propre, FGSM, PGD-10 à 2, 4 et 8/255) pour M_FL et M_FL-AT ; contrôles d'alerte FGSM/PGD, et PGD renforcé (50 itérations × 5 départs) en cas d'alerte (réalisé : voir les étapes ci-dessus)
- [x] Application de la règle D6 (propre et PGD, validation uniquement) et gel de M* **avant** toute évaluation test d'E4 (réalisé : voir les étapes ci-dessus)
- [x] Évaluation test des 4 comparaisons sur la grille ε, contrôles de cohérence (réalisé : voir les étapes ci-dessus)

**Validation :** courbes accuracy/ε ; contrôles de cohérence documentés ; M* gelé avant la première ligne E4 de `test_log.csv`.
**Point d'approbation :** confirmation de M*.

## Phase 5 — Calibration, explicabilité et attention (E3, E6)

**Statut : TERMINÉE le 13/12/2026** (E3 close le 09/12/2026 ; E6 close le 13/12/2026 : gel `141a19f`, amendement T4 FP32 `ba5fc68`, `E6_TEST` unique au commit `c2d0135` ; CR8 satisfait ; preuves `results/freeze.json` (36 entrées), `results/test_log.csv` (30 lignes), `results/E6_test_summary.json`, `results/E6/`).
**Objectif :** rendre la confiance exploitable et évaluer les explications.
**Dépendances :** Phase 4 terminée ; M* = `E2-DIR05-s0` (gelé) ; logits test gelés `E1_test_logits.npz` (SHA-256 `07e5313f…`) et `E2_test_logits.npz` (Drive).

Étapes E3 (approuvées le 08/12/2026 ; M_FL-AT calibré sur validation seulement, métriques test calibrées indisponibles) :
- [x] `src/calibration.py` : T sur la grille de 400 valeurs log-espacées dans [0,25 ; 8], NLL sommée sur toutes les images de validation (poids réel de chaque client) ; τ = 10ᵉ percentile des confiances calibrées de M* sur l'histogramme agrégé (10 000 bins), acceptation si bin ≥ bin seuil, couverture obtenue et égalités au seuil rapportées ; ECE 15 bins, NLL, Brier, reliability, risk-coverage, AURC ; `evaluate_frozen_logits` (verrou, hash des logits archivés, accès unique) ; `tests/test_calibration.py` (9 tests)
- [x] Notebook 05 (`05_calibration.ipynb`) : `E3_REPORT` par défaut (validation seulement ; CENT = `E1-DEIT-s0`, compté une fois) ; `E3_TEST` verrouillé ; exécution à blanc sur CPU avec données synthétiques
- [x] `E3_REPORT` sur Colab (08/12/2026 23:24, commit `12f6eec`) : T = 1,0211 (R18), 1,2361 (DEIT = CENT), 1,0035 (IID), 1,0211 (M*), 0,6170 (M_FL-AT), aucun au bord de la grille ; τ(M*) = 0,9968, couverture de validation 90,13 % (9 017 / 10 004 ; 18 images dans l'intervalle du seuil)
- [x] Gel E3 publié (`results/freeze.json`, 30 entrées : 24 inchangées + 6 E3) ; `results/E3_validation_summary.json`, `results/calibration.json` et la figure de fiabilité versionnés
- [x] `E3_TEST` (Colab CPU, 09/12/2026 00:12:17, commit `3554be2`, après la publication du gel à 23:38:46 UTC) : 4 variantes calculées une fois chacune à partir des seuls logits test archivés, sans modèle exécuté ; M_FL-AT indisponible (logits test propres non sauvegardés). M* : ECE 0,02116 → 0,02059, NLL 0,1429 → 0,1410, couverture à τ 79,35 % (validation 90,13 %), accuracy des acceptées 99,19 %, 82,4 % des erreurs signalées
- [x] Preuves versionnées : `results/test_log.csv` (26 lignes uniques), `results/E3_test_summary.json` (fichiers par variante sur Drive)

Étapes E6 (plan approuvé le 10/12/2026 : M_FL-AT inclus, FP32, CPU Colab prioritaire, GPU sur approbation séparée, protocole N0 intégral ; variantes `E1-R18-s0`, `E1-DEIT-s0`, `E2-DIR05-s0` = M*, `E4-FLAT-DIR05-s0`) :
- [x] `src/explain.py` : Grad-CAM (`layer4`, logit de la classe prédite, ReLU, 7×7 → 64×64), attention explicite softmax(QKᵀ/√d_h) avec parité timm < 1e-5, lignes CLS→patchs (12 couches × 3 têtes), entropie (ligne CLS restreinte aux 196 patchs, renormalisée, nats et normalisée par log 196), rollout (moyenne des têtes, 0,5·A + 0,5·I, renormalisation, R = A₁₂…A₁, 14×14 → 64×64), suppression (900 images, 410/1 024/2 048 positions, couleur moyenne, 5 ordres aléatoires partagés et emboîtés, cible fixe), sanity check (réinitialisation complète sur une copie, Spearman sur 100 images), règles d'échantillonnage et de planche, `run_variant` verrouillé et reprenable (étapes atomiques, manifeste haché), `E6_CONFIG` haché
- [x] `tests/test_explain.py` (26 tests CPU) ; suite complète : 105 réussis, 1 ignoré (GPU)
- [x] Critères E6 approuvés le 10/12/2026 avant le pilote ; H6b clarifiée (moyenne des |Spearman|, borne haute de l'IC < 0,5, au moins 80 paires exploitables ; Spearman signé rapporté)
- [x] Notebook `05b_explain.ipynb` (nommé hors de la série 06, réservée à `06_edge.ipynb`) : `PILOT` par défaut (benchmark sur 18 images de validation), `E6_REPORT` (gel sans accès au test), `E6_TEST` verrouillé (`CONFIRM_E6_TEST`) ; exécution à blanc des 3 modes avec données et checkpoints synthétiques (verrous, interruption et reprise, refus vérifiés)
- [x] `PILOT` sur Colab CPU (11/12/2026, commit `6bcf2bb`, validation seulement) : 10 artefacts vérifiés et archivés (`results/E6_pilot_benchmark.json`, `results/figures/E6_pilot_val_*.png`) ; parité 0,0 ; projection `E6_TEST` 1,544 h CPU (estimation) ; mémoire mesurée en local pour 900 images (pic 2,8 Gio) ; gel et journal inchangés
- [x] `E6_REPORT` (Colab CPU, 12/12/2026 21:29:03 UTC, commit `141a19f`) : 5 entrées E6 ajoutées aux 30 entrées inchangées ; vérifié et publié (`results/freeze.json`, 35 entrées, SHA-256 `509c5c52…dd86`, identique au fichier de Colab) ; `E6_config.json` et `E6_report_checks.json` archivés ; journal à 26 lignes
- [x] Verrou d'intégrité d'`E6_TEST` renforcé (12/12/2026) : gel et `E6_report_checks.json` ancrés au commit `f5a44a0`, `data.py`, MD5 du dataset, classement de l'état sauvegardé avant toute lecture du test ; exécution à blanc et 106 tests réussis ; gel inchangé
- [x] Préparation du passage au GPU T4 FP32 (13/12/2026) : `src/explain.py` compatible CUDA (sorties CPU identiques au code gelé), tolérances fixées avant le benchmark, modes `GPU_BENCH` et `E6_AMEND`, verrou étendu à l'amendement ; exécution à blanc et tests
- [x] Empreintes de `explain.py` vérifiées (`d1e09ccf…` = gel ; `52cbc299…` était une erreur de rapport due à une copie CRLF) ; décisions du benchmark approuvées (tolérances, T4 seule en FP32 strict, `warn_only` avec répétabilité bit à bit) ; avertissements enregistrés par `GPU_BENCH`
- [x] `GPU_BENCH` sur Colab T4 (13/12/2026, commit `2741aef`, validation) : 72 contrôles réussis, deux exécutions GPU identiques bit à bit, aucun avertissement ; CPU 59,4 s, GPU 4,1 s (×14,4) ; projection `E6_TEST` T4 177 s ; validé par Anasse ; `E6_AMEND` autorisé
- [x] `E6_AMEND` (Colab T4, 13/12/2026 14:15:58 UTC, commit `73720d9`, 45 tests réussis dont 4 CUDA, pilote 580.82.07) ; gel à 36 entrées (`9a891663…`, les 35 premières inchangées) et benchmark (`4e8911ae…`) publiés sans modification
- [x] Amendement publié (`ba5fc68`) et ancré dans le notebook (commit, SHA-256 du gel amendé et du benchmark) ; réglages d'exécution vérifiés égaux à ceux du benchmark (`warn_only` compris)
- [x] `E6_TEST` (Colab T4, 13/12/2026 15:37–15:39, commit `c2d0135`) : une exécution par variante, 4 lignes de journal ; vérifié à partir des fichiers archivés (manifestes, empreintes, indices, planche, statistiques recalculées) ; H6a confirmée pour M_FL-AT seulement ; H6b confirmée pour les trois ViT, `insufficient_pairs` pour R18 (73/100) ; H6c confirmée pour les trois ViT ; E6 et la Phase 5 closes
**Livrables :** `src/calibration.py`, `src/explain.py`, `notebooks/05_calibration.ipynb`, `notebooks/05b_explain.ipynb`, résultats E3 et E6 dans `results/` (fichiers par variante sur Drive, `MyDrive/MediTrust/results/E6/`), `calibration.json`.

- [x] Temperature scaling (grille de T, protocole E3), ECE, NLL, Brier, reliability diagrams, risk-coverage et AURC pour toutes les variantes, sur la validation
- [x] Seuil τ (D7) sur la validation de M*
- [x] Grad-CAM, attention par tête, rollout, entropie
- [x] Gel de T et τ, puis évaluation test d'E3
- [x] Gel des paramètres E6 (protocole, §7.2), puis évaluation test d'E6
- [x] Test de suppression et sanity check de randomisation
- [x] Planches qualitatives et rédaction des limites interprétatives (`PROJECT_STATUS.md`) ; reste pour le rapport final : résolution des planches et lisibilité du graphique du sanity check, sans modifier les données

**Validation :** tableaux E3 (validation et test, avant et après) ; tableau E6 chiffré ; T, τ et paramètres E6 gelés avant leurs évaluations test.

## Phase 6 — Optimisation Edge (E5)

**Objectif :** comparer FP32 et INT8 à conditions égales.
**Statut : TERMINÉE le 18/12/2026** (gel `75db8f0`, ancrage `a54965c`, benchmark `6713a32`, `E5_TEST` unique au commit `9fc590b` ; preuves `results/freeze.json`, `results/test_log.csv`, `results/E5_test_summary.json`, `results/E5_test/`, `results/E5_benchmark/`). Maintenue et obligatoire (thème T12). Placée après la Phase 5 dès la roadmap initiale, car elle réutilise T et τ de M* (recalibration de T pour l'INT8, effet sur τ). Elle ne dépend pas d'E6, et E6 ne dépend pas d'elle.
**Dépendances :** Phase 5 (M*, T).
**Livrables :** `src/edge.py`, `notebooks/06_edge.ipynb`, `results/E5/`, ONNX FP32 et INT8 sur Drive.

- [x] Plan E5 approuvé (13/12/2026) : M* dynamique seulement, matrice R18/DEIT × {statique, dynamique}, 8 évaluations ONNX, Colab CPU pour les métriques, PC local pour la latence, identifiants `E5-<run>-<méthode>`
- [x] `src/edge.py`, `tests/test_edge.py` (26 tests, 34 après le correctif mémoire), `notebooks/06_edge.ipynb` (`E5_PILOT` par défaut, `E5_REPORT`, `E5_BENCHMARK`, `E5_TEST`), exécution à blanc synthétique (verrous, incompatibilité, interruption, reprise)
- [x] Premier `E5_PILOT` (Colab CPU, `9006ae0`) : arrêt par saturation de la RAM ; cause (calibration ONNX Runtime gardant toutes les activations, train complet en mémoire) corrigée sans changement de configuration : Percentile exact à mémoire bornée, quantification isolée et surveillée, lecture en flux, instrumentation mémoire
- [x] `E5_PILOT` relancé sur Colab CPU (`346ba98`, 503 s, pic 4,0 Go), archivé dans `results/E5_pilot.json` (SHA-256 `812080a7…e3c`)
- [x] Stratégie B approuvée et implémentée (14/12/2026) : référence PyTorch de CR7 sur T4 en FP32 strict, critère T4/CPU (accord 100 %, écart < 1e-4), verrou CPU, `E5_REPORT` reprenable, projection corrigée (coûts fixes et proportionnels séparés)
- [x] `E5_CPU_DIAG` (Colab CPU, `dde6a67`, 16/12/2026) vérifié indépendamment et archivé (`results/E5_cpu_diag.json`, SHA-256 `373291a1…598e` ; logits hors Git, `15a3498d…6a01`)
- [x] Décision (16/12/2026, avant gel) : lot scientifique 1 pour les 8 variantes (validation et test), threads 0 conservés
- [x] `E5_TORCH_CHECK` (Colab T4, `5d181b6`, 17/12/2026) vérifié et archivé (`results/E5_torch_check.json`, SHA-256 `68e88f9b…81ed` ; logits hors Git, `ab439e14…efdc8`) : max |Δ| T4/CPU ≤ 3,8·10⁻⁵, répétition identique au bit ; CR7 préliminaire sur 180 images ≤ 9,5·10⁻⁵
- [x] `E5_TORCH_REF` sur T4 (`f17eeb3`, 17/12/2026, 31,7 s) vérifié ; manifestes archivés dans `results/E5_torch_ref/` (global `5af73d7a…c13b`), logits hors Git ; 180 images communes identiques au bit au contrôle ; accuracy et macro-F1 identiques à E3
- [x] Décision (17/12/2026) : premier CPU Colab attribué au lancement d'`E5_REPORT` retenu, enregistré avant toute évaluation, verrou strict ensuite
- [x] `E5_REPORT` sur Colab CPU (`defd3ae`, 17/12/2026, 23 étapes, CPU modèle 79 identique au pilote) vérifié indépendamment ; CR7 sur 10 004 images (écart ≤ 1,74·10⁻⁴) ; sorties de console perdues (limite de traçabilité documentée)
- [x] Gel E5 publié (18/12/2026, `75db8f0`) : 45 entrées, SHA-256 `8ff7b6d6…9596`, 36 entrées antérieures inchangées ; ancré dans le notebook 06
- [x] Export ONNX de M* et test de parité (CR7)
- [x] Quantification statique et dynamique ; matrice de compatibilité 2 × 2 sur les modèles E1 (8 variantes compatibles)
- [x] Banc de latence sur CPU Colab et PC local, avec drapeaux CPU journalisés (18/12/2026) : une session Colab (verrou CPU vérifié) et deux sessions locales, archivées dans `results/E5_benchmark/` ; session 2 = référence locale descriptive (désignée après les mesures), session 1 = analyse de sensibilité ; H5c descriptive
- [x] Recalibration de T pour l'INT8 sur la validation et effet sur τ (descriptif)
- [x] Gel de la méthode de quantification, de la méthode de calibration et de T_INT8 (gel E5 du 18/12/2026)
- [x] Évaluation test (`E5_TEST`, Colab CPU, 18/12/2026, une fois par variante) vérifiée et archivée ; H5a soutenue 4/5, H5b non soutenue, H5c descriptive, H5d soutenue 3/5

**Validation :** tableau E5 complet sur les deux plateformes ; parité vérifiée ; gel antérieur à l'évaluation test.

## Phase 7 — Application Gradio et évaluation finale

**Objectif :** démonstrateur fonctionnel et tableau de bord QR0.
**Dépendances :** Phases 5 et 6.
**Livrables :** `app/app.py`, tableau de bord final, README complet.

- [x] 7.0 · Prototype technique et identité visuelle H&E Paper (environnement dédié `.venv-app`, `requirements-app.txt`, navigation persistante, routes `/`, `/analysis`, `/federated`, `/trust`, `/edge`) ; direction artistique validée par Anasse le 19/12/2026
- [x] 7.1 · Fondation technique (configuration, vérification SHA-256 des artefacts contre le gel, sessions ONNX FP32/INT8, prétraitement, T et τ gelés, services de prédiction, de comparaison et d'explication PyTorch FP32, confidentialité locale, tests)
- [x] 7.2 · Finalisation d'Image analysis (affichage des probabilités cohérent avec la règle gelée, mode Compare neutre, avertissement des images importées, infobulles attention et latence, diagnostic INT8 descriptif) et préparation de CR9 (`docs/CR9_VERIFICATION.md`)
- [x] Application conforme au cahier des charges, §12.3 : cinq espaces fonctionnels (Overview, Image analysis, Federated learning, Trust & robustness, Edge AI) ; FP32/INT8, confiance calibrée, revue experte, explication, latence, avertissement ; résultats archivés avec leurs sources
- [ ] Vérification manuelle (CR9) sur des images de **validation** uniquement ; capture d'écran. *Clarification D7-9 (19/12/2026) : l'application n'utilise aucune image ni étiquette de test ; la vérification manuelle porte sur les 18 exemples de validation construits par `scripts/build_examples.py` (règle déterministe) et, si besoin, sur d'autres images de validation.* **Statut : partielle** (lancement et étape A sur #7384 observés par Anasse ; autres étapes couvertes à des degrés divers par les contrôles techniques ; exécution manuelle complète à faire)
- [x] 7.3 · Couche de données et tableau scientifique QR0 construit uniquement à partir des JSON (`results/QR0/`, `scripts/build_qr0.py`) : entrées minimales vérifiées (D7-10, D7-11), tests publics et contrôle privé facultatif, deux revues indépendantes ; publié le 20/12/2026
- [x] 7.4 · Finalisation de l'Overview et espace Edge AI (données QR0 et E5 archivées, intégrité du tableau QR0 vérifiée par l'application) ; publié le 20/12/2026
- [x] 7.5 · Espace Trust & robustness (E3 calibration et abstention, E4 robustesse, E6 explications), à partir de la maquette locale ; publié le 21/12/2026
- [x] 7.6 · Espace Federated learning (E1, E2 : protocole, régimes, bootstrap apparié, partition non-IID, modèles locaux, communication ; courbes de validation seulement si les historiques vérifiés hors Git sont présents) ; publié le 21/12/2026
- [x] Figures scientifiques de synthèse depuis les JSON publics (`scripts/make_figures.py`, `docs/figures/`) ; captures de l'application (`docs/screenshots/`)
- [x] Tableau de bord final dans `results/`, construit uniquement à partir des JSON (`results/QR0/`)
- [x] README : installation, lancement, architecture, résultats, captures, figures, tests, CR9, limites, attributions (21/12/2026 ; relecture par Anasse à faire)
- [ ] Décision go/no-go pour T13 (approbation)

**Validation :** CR9 ; tableau de bord dans `results/` ; README relu.

## Phase 8 — Apprentissage continu (optionnel, E7)

**Objectif :** mesurer l'oubli et l'effet d'EWC.
**Dépendances :** go explicite en fin de Phase 7.
**Livrables :** fonctions EWC (dans `src/train.py`), `notebooks/07_continual.ipynb`, `results/E7/`.

- [ ] Fisher diagonale, perte EWC
- [ ] Runs naïf et EWC (grille λ sur la validation)
- [ ] Tableau oubli/plasticité

**Validation :** JSON E7 et tableau.

## Phase 9 — Rapport final et présentation

**Objectif :** communiquer des résultats vérifiés.
**Dépendances :** Phase 7 (et 8 si retenue).
**Livrables :** rapport, diapositives, démonstration.

- [ ] Rapport structuré selon la progression demandée par le module : problématique → concepts → méthode → expérience → analyse → conclusion
- [ ] Chaque chiffre est relié à un JSON de run ; hypothèses et résultats séparés
- [ ] Limites et perspectives (FedProx/FedBN, DP, AutoAttack, résolution supérieure, CLIP)
- [ ] Revérification des références
- [ ] Répétition de la démonstration depuis une session vierge

**Validation :** relecture croisée ; démonstration reproduite.
