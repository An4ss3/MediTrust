# MediTrust — Project Status

**Dernière mise à jour :** 30/11/2026, session 8 (Kiro)

## Phase actuelle
**PHASE 2 — BASELINES CNN ET VIT (E1) : GEL ET ÉVALUATION TEST**

## Statut
**E1 ENTRAÎNÉ (6 RUNS) ; D3 APPLIQUÉ SUR LA VALIDATION → M = DEIT (enregistré le 30/11/2026, avant toute évaluation test) ; `E1_REPORT` ET `E1_TEST` PRÊTS, NON EXÉCUTÉS.** Le test n'a jamais été évalué.

## Dépôt
- URL : https://github.com/An4ss3/MediTrust (public), branche `main`.
- Identité Git configurée pour ce dépôt seulement : `Anasse Harki <202443320+An4ss3@users.noreply.github.com>`.
- Colab clone le dépôt sans identifiants et ne pousse jamais.

## Environnement
| Élément | Local, Python système | Local, `.venv` (vérification Phase 2, ignoré par Git) | Colab |
|---|---|---|---|
| Python | 3.13.9 | 3.13.9 | 3.13.16 (pilote) |
| numpy | 2.3.4 | 2.5.5 | relevée dans les JSON de runs |
| torch | non installé | 2.15.0+cpu | 2.14.1+cu130 (préinstallé), GPU Tesla T4 |
| timm | — | 1.0.31 | 1.0.31 |
| onnx / onnxruntime | — | 1.23.2 / 1.32.0 | installés par `requirements.txt` |
| scikit-learn | 1.7.2 | dernière version | préinstallé |
| pytest | 9.2.0 | dernière version | installé si absent |

`requirements.txt` : bornes inférieures (numpy, matplotlib, pytest, torch, timm, scikit-learn, onnx, onnxruntime). Les versions exactes de chaque run sont enregistrées dans son JSON (`env`).

## Travail réalisé (avec preuve)
- Sessions 1–2 : spécifications v0.1 et v0.2.
- Session 3 : Phase 1 implémentée (commits `627e424`, `85700f3`).
- **22/11/2026 : Phase 1 validée sur Colab par Anasse et approuvée** (14 tests réussis, effectifs officiels, hash `IID` et `DIR05` identiques aux fichiers versionnés).
- Session 4 (Phase 2, préparation) :
  - `src/models.py` : `MediTrustModel` ([B,3,64,64] dans [0,1] → resize bilinéaire 224 → normalisation ImageNet → backbone timm → 9 logits). ResNet-18 `resnet18.tv_in1k` (11 181 129 paramètres avec la tête à 9 classes) et DeiT-Tiny `deit_tiny_patch16_224.fb_in1k` (5 526 153). Recalcul explicite de l'attention (T1), export ONNX.
  - `src/evaluate.py` : prédiction, statistiques suffisantes et `metrics_from_stats` (accuracy, macro-F1, NLL, Brier, ECE, AUROC par histogramme avec borne d'erreur, rappel par classe, matrice de confusion), AUROC exacte (scikit-learn), registre de gel `freeze()` et verrou `evaluate_test()`.
  - `src/train.py` : `fit()` (SGD momentum 0,9, weight decay 1e-4, cosinus constant par époque, batch 128, AMP fp16 sur GPU, clipping 1,0, dernier checkpoint), reprise automatique, temps par époque, mémoire GPU maximale, JSON par run ; `estimate_budget()` (niveaux N0–N2).
  - Poids pré-entraînés téléchargés et vérifiés en local : sortie (16, 9) finie pour les deux modèles ; export ONNX : R18 42,6 Mo, écart max 7,4e-6 ; DEIT 21,2 Mo, écart max 5,3e-6 ; argmax identiques.
  - Tests : **34 réussis** dans `.venv` (dont les tests sur le vrai dataset) ; **16 réussis, 4 ignorés** avec le Python système sans torch.
  - `notebooks/02_baselines.ipynb` : modes `PILOT` (défaut), `LR_SEARCH`, `FULL_E1` (verrouillé par `CONFIRM_FULL_E1` et `FROZEN_LR`). Le split test est retiré de la mémoire après chargement. Exécution de contrôle sur CPU avec données réduites (`MEDITRUST_SMOKE=1`) : les 3 modes passent ; l'interruption puis la reprise fonctionnent ; le garde-fou `FULL_E1` bloque. Les chiffres de temps de cette exécution CPU n'ont aucune valeur de budget.
- Session 5 : correction de la reprise sur GPU (commit `63a25f6`, voir « Incidents »).
- **22/11/2026 : pilote GPU exécuté par Anasse sur Colab (T4, commit `63a25f6`, `MODE = "PILOT"`, `SMOKE = false`) et revu par Anasse et ChatGPT.** Valeurs rapportées depuis `P2-pilot.json` (fichier sur Drive, non versionné, non inspecté par Kiro) :

  | Modèle | Run | Temps/époque | Débit train | Validation | Pic GPU | Checkpoint |
  |---|---|---|---|---|---|---|
  | R18 | `LR-R18-lr0.01-s0` | 101,17 s | 889,57 img/s | 4,24 s | 3 285 Mo | 85,41 Mo |
  | DEIT | `LR-DEIT-lr0.01-s0` | 119,15 s | 755,34 img/s | 4,51 s | 3 302 Mo | 42,27 Mo |

  Contrôles d'architecture, exports ONNX et recalcul de l'attention réussis sur Colab. Ces mesures reproduisent exactement, avec `estimate_budget`, les projections de 7,50 h (M = R18) et 8,28 h (M = DEIT), marge de 30 % incluse.
- Session 6 : cellule `LR_SEARCH` du notebook 02 complétée (indique pour chaque run s'il est réutilisé ou entraîné, vérifie 2 époques terminées, enregistre `P2-lr-search.json` sur Drive). Vérifiée par une exécution à blanc avec `fit()` simulé (aucun entraînement local) : runs à 0,01 réutilisés, règle macro-F1 puis NLL correcte.
- Entre le 22 et le 29/11/2026 : exécution de `LR_SEARCH` bloquée temporairement par le quota GPU du Colab gratuit.
- **29/11/2026 : `LR_SEARCH` terminé sur Colab par Anasse ; `P2-lr-search.json` revu par Anasse et ChatGPT.** Valeurs rapportées (fichier sur Drive, non inspecté par Kiro). Validation uniquement, époque 2, seed 0 :

  | Modèle | lr 0,003 (macro-F1 / NLL) | lr 0,01 | lr 0,03 | lr gelé |
  |---|---|---|---|---|
  | R18 | 0,985868 / 0,050297 | 0,992053 / 0,028167 | 0,991826 / 0,026286 | **0,03** |
  | DEIT | 0,976244 / 0,077068 | 0,986626 / 0,042767 | 0,982707 / 0,049610 | **0,01** |

  Règle du protocole §4.1 : R18 : 0,01 et 0,03 sont à 0,000227 de macro-F1 (≤ 0,001), le départage par la NLL de validation la plus basse donne 0,03. DEIT : 0,01 dépasse 0,03 de 0,0039 (> 0,001) et est retenu sans départage.
- Session 7 : `FROZEN_LR = {"R18": 0.03, "DEIT": 0.01}` inscrit dans le notebook 02 (`CONFIRM_FULL_E1` reste `False`). Tableau §9 du protocole aligné sur le budget mesuré approuvé (≈ 191,6 U, dont E4 ≈ 37,6 U). Vérification à blanc de `FULL_E1` avec `fit()` simulé : refus sans confirmation ; avec confirmation, 6 runs `E1-{R18,DEIT}-s{0,1,2}` à 10 époques et aux lr gelés.
- **30/11/2026 : `FULL_E1` terminé sur Colab par Anasse.** Les 6 JSON (`status = complete`, `epochs_completed = 10`, seeds 0, 1, 2) ont été revus par Anasse et ChatGPT. Valeurs rapportées (fichiers sur Drive, non inspectés par Kiro), **validation uniquement**, moyenne sur 3 seeds (écart-type d'échantillon pour la macro-F1) :

  | Modèle (lr) | Accuracy | Macro-F1 | AUROC macro | NLL | ECE |
  |---|---|---|---|---|---|
  | R18 (0,03) | 0,99836732 | 0,99835345 ± 0,00038676 | 0,99999543 | 0,00529188 | 0,00077666 |
  | DEIT (0,01) | 0,99733440 | 0,99728779 ± 0,00010442 | 0,99998592 | 0,00908740 | 0,00169410 |

  Entraînement cumulé ≈ 1,844 h pour 60 époques (2 × 3 × 10).
- **30/11/2026 : D3 appliqué (règle pré-enregistrée, validation uniquement).** Écart de macro-F1 moyenne R18 − DEIT = 0,99835345 − 0,99728779 = 0,00106566, soit 0,107 point ≤ 1 point → **M = DEIT**, approuvé par Anasse et ChatGPT. ResNet-18 reste la baseline CNN. La décision ne sera pas modifiée par les résultats de test.
- Session 8 :
  - `src/evaluate.py` : `evaluate_test` refuse désormais aussi un checkpoint différent du SHA-256 gelé et une seconde évaluation d'un même run (sauf `allow_repeat=True`, réservé à la règle 7.1-6). Le journal enregistre le SHA-256. Ajouts : `frozen_items`, `logged_runs`, `sha256_file`, `aggregate_runs` (moyenne et écart-type d'échantillon) et `paired_bootstrap` (IC à 95 % de l'écart entre modèles, protocole §10).
  - Notebook 02 : modes `E1_REPORT` (vérification des 6 runs, agrégats, CR3, D3 recalculé et comparé à la décision approuvée, courbes, gel par run avec SHA-256 du checkpoint dans `freeze.json` sur Drive ; CPU suffisant) et `E1_TEST` (verrouillé par `CONFIRM_E1_TEST` ; n'accepte que les runs gelés dans la copie **GitHub** de `results/freeze.json` ; vérifie tous les hash et l'absence d'accès antérieur avant de charger le test). Toutes les sorties vont sur Drive.
  - Vérification à blanc sur données synthétiques (aucune donnée de test réelle) : agrégats et D3 corrects ; `E1_REPORT` idempotent ; `E1_TEST` refusé sans confirmation, sans gel sur GitHub, en cas de second accès et en cas de checkpoint modifié (aucune évaluation partielle).

## Tâche en cours
Approbation de l'exécution de `E1_TEST` sur Colab (gel E1 publié sur GitHub le 02/12/2026).

## Prochaine tâche
1. Anasse (après approbation) : `MODE = "E1_TEST"` avec `CONFIRM_E1_TEST = True` sur GPU, puis envoyer `test_log.csv` et `E1_test_summary.json`.
2. Kiro : versionner `results/test_log.csv` et `E1_test_summary.json`, compléter le tableau E1.
3. Phase 3 (FedAvg avec DEIT) : étapes d'implémentation listées dans `ROADMAP.md`.

## Décisions en attente
- **D15** : confirmation par l'enseignant que T4 est couvert sans CLIP/VLM. CLIP n'est pas implémenté.
- **D14** : jour exact du rendu en décembre 2026.
- **D6** : accepté provisoirement ; seuils de 2 et 5 points à confirmer avant la Phase 4.

## Blocages connus
- D15 non confirmée.
- Disponibilité du GPU Colab gratuit (quota déjà atteint une fois) : la reprise sur checkpoint limite la perte à une époque en cours.

## Budget de calcul
**Niveau N0 approuvé le 22/11/2026.** ≈ 191,6 U (protocole §9). Avec M = DEIT : projection totale 8,28 h (marge 30 % incluse), contingence PGD renforcé +2,4 h. Consommé : pilote et recherche du lr (12 U, ≈ 0,4 h) ; E1 (60 U, ≈ 1,844 h d'entraînement mesuré, contre 1,91 h projetées avec validation). Reste projeté (E2–E6, M = DEIT) : ≈ 4,1 h sans marge, ≈ 5,3 h avec marge. N0 reste valable.

## Dernière expérience validée
E1, entraînement (`E1-{R18,DEIT}-s{0,1,2}`, 30/11/2026), validation uniquement. Évaluation test d'E1 non faite.

## Décisions de projet actées
- Spécifications v0.2 approuvées le 22/11/2026, v0.3 pour la clarification de D6.
- Phase 1 approuvée le 22/11/2026.
- Pilote GPU validé et **budget N0 approuvé** le 22/11/2026 (aucune réduction d'époques, de seeds ni de résolution).
- **lr gelés le 29/11/2026 : R18 = 0,03 ; DEIT = 0,01** (règle §4.1, validation uniquement). Ne pas les modifier sans approbation explicite.
- **D3, 30/11/2026 : modèle de pipeline M = DeiT-Tiny** (écart de macro-F1 de validation 0,107 point ≤ 1 point). ResNet-18 = baseline CNN. Irrévocable vis-à-vis des résultats de test.
- Dépôt public `An4ss3/MediTrust`.
- Dataset : PathMNIST+ 64×64, splits officiels, test réservé à l'évaluation finale.
- Six thèmes obligatoires : T1, T4, T9, T10, T11, T12. T13 optionnel.
- Partitions de référence : `IID_k4_s0` (sha256 `609240177941c0ed…`) et `DIR05_k4_s0` (`e56860455cfc27fb…`).
- Le run pilote à lr = 0,01 (`LR-{R18,DEIT}-lr0.01-s0`, 2 époques, seed 0) est aussi le premier run de la recherche du lr (aucun calcul perdu).
- Prototype de recherche : aucune revendication clinique, de confidentialité formelle ni de déploiement edge réel.

## Registre de gel (protocole, §7)
Chaque entrée est ajoutée avant l'évaluation test correspondante : date, commit, run_id, éléments gelés. Elle est recopiée dans `results/freeze.json` (via `src.evaluate.freeze`).

| Date | Expérience | Éléments gelés | Commit |
|---|---|---|---|
| 30/11/2026 | E1 (décision) | **D3 : M = DEIT** (macro-F1 de validation moyenne R18 0,99835345, DEIT 0,99728779, écart 0,00106566 ≤ 0,01) ; lr R18 0,03 / DEIT 0,01 ; niveau N0 ; 10 époques ; checkpoints de la dernière époque `E1-{R18,DEIT}-s{0,1,2}/last.pt` ; aucune évaluation test effectuée | commit qui introduit cette ligne |
| 02/12/2026 00:04:56 (Colab, `E1_REPORT`) | E1 (par run) | 6 entrées dans `results/freeze.json`, chacune avec lr, seed, 10 époques, N0, CR3 (3 contrôles réussis), D3 = DEIT et SHA-256 du checkpoint : `E1-R18-s0` `e24fa8e2…`, `E1-R18-s1` `daba1ebd…`, `E1-R18-s2` `072fb6ef…`, `E1-DEIT-s0` `d15debc6…`, `E1-DEIT-s1` `855de541…`, `E1-DEIT-s2` `f7a95d64…` (hash complets dans le fichier). Versionné sur GitHub avant toute évaluation test | `20aaea4` (code) ; publication : commit qui introduit cette ligne |

## Journal des évaluations sur le test
Aucune évaluation de modèle sur le test. Le journal sera `MyDrive/MediTrust/results/test_log.csv`, versionné ensuite sous `results/test_log.csv`.

## Déviations au protocole
Aucune.

## Incidents
- 22/11/2026, pilote GPU (`LR-R18-lr0.01-s0`) : la reprise après l'interruption volontaire de l'époque 1 a échoué (`TypeError: RNG state must be a torch.ByteTensor`). Cause : le checkpoint était chargé avec `map_location=<cuda>`, ce qui déplaçait aussi l'état RNG CPU sur le GPU. Correction : chargement sur CPU, l'état RNG CUDA étant désormais aussi sauvegardé et restauré. Test de régression ajouté (`test_resume_rng_state_stays_on_cpu`, et `test_interrupt_resume_on_gpu` exécuté sur Colab). Le checkpoint de l'époque 1, déjà écrit, est intact et réutilisable. Méthodologie inchangée.

## Risques techniques suivis
- L'export ONNX utilise l'exportateur TorchScript (`dynamo=False`), déclaré obsolète par PyTorch 2.15 mais fonctionnel. À revérifier en Phase 6 ; repli : exportateur `torch.export`.
- Données d'entraînement placées sur le GPU (uint8, ≈ 1,1 Go) pour éviter le goulot CPU de Colab ; la mémoire GPU maximale sera mesurée par le pilote.

## Procédure de reprise de session
1. Lire ce fichier.
2. Consulter `ROADMAP.md` (première case non cochée de la phase courante).
3. Relire les sections pertinentes du cahier des charges et du protocole.
4. Reprendre la prochaine tâche sans refaire le travail validé.
5. En fin de session, mettre à jour ce fichier : date, travail réalisé avec preuve, tâche suivante, décisions, gels, déviations, blocages.
