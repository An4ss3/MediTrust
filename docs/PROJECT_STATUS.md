# MediTrust — Project Status

**Dernière mise à jour :** 09/12/2026, session 18 (Kiro)

## Phase actuelle
**PHASE 5 — CALIBRATION ET EXPLICABILITÉ (E3, E6) : E3 TERMINÉE, E6 IMPLÉMENTÉE SUR CPU** (E1 02/12, E2 04/12, E4 08/12, E3 09/12/2026)

## Statut
**E3 CLOSE. E6 IMPLÉMENTÉE ET TESTÉE SUR CPU ; CRITÈRES E6 APPROUVÉS (10/12/2026) ; PILOTE DE VALIDATION AUTORISÉ, NON ENCORE EXÉCUTÉ.** Aucun accès au test E6, aucun gel E6.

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
- **10/12/2026 : E6 implémentée sur CPU (non exécutée sur Colab).** Plan approuvé : M_FL-AT inclus ; FP32 ; CPU Colab prioritaire (GPU sur approbation séparée) ; protocole N0 intégral ; ordre E1 → E2 → E4 → E3 → E6 → E5. Variantes : `E1-R18-s0` (Grad-CAM), `E1-DEIT-s0`, `E2-DIR05-s0` (= M*), `E4-FLAT-DIR05-s0` (attention brute, entropie, rollout). T = valeurs exactes des entrées E3 (non arrondies, non réajustées) ; checkpoints vérifiés contre les gels sources et contre le hash enregistré par l'entrée E3.
  - Code : `src/explain.py` (Grad-CAM, attention explicite et parité, rollout, entropie, suppression, sanity check, règles de sélection, `run_variant` verrouillé et reprenable, `E6_CONFIG` et son hash) ; `tests/test_explain.py` (22 tests : formes et valeurs des cartes, cartes constantes et non finies, rollout calculé à la main sur 3 couches et ordre des produits, parité < 1e-5 et logits égaux à l'attention fusionnée, entropie uniforme = log 196 et one-hot = 0, nombre exact de pixels supprimés et couleur de remplissage, ordres aléatoires reproductibles et emboîtés, départage des égalités, cible fixe après suppression, randomisation sur une copie avec poids et état RNG d'origine inchangés et statistiques BatchNorm remises à 0/1, Spearman indéfini, échantillon 100 par classe, règle de planche, verrous : run non gelé, checkpoint différent, hash déclaré différent, run journalisé sans résultat ; reprise après interruption sans recalcul, configuration changée refusée, étape altérée refusée, résultat sauvegardé mais non journalisé journalisé une seule fois). Suite complète : 101 réussis, 1 ignoré (GPU).
  - Notebook `notebooks/05b_explain.ipynb` (nom choisi pour ne pas entrer en conflit avec `06_edge.ipynb`) : `PILOT` (défaut, validation seulement), `E6_REPORT` (gel, sans test), `E6_TEST` (verrouillé). Purge des modules `src`, commit, versions, SHA-256 complets des fichiers `src`, refus d'un runtime GPU sauf `ALLOW_GPU_RUNTIME`. Le chargeur ne lit que la partition demandée du fichier `.npz` (MD5 vérifié) : le test n'est jamais chargé en `PILOT` ni en `E6_REPORT`.
  - Exécution à blanc (CPU, données, checkpoints, gels et journaux synthétiques) : `PILOT` sans lecture du test ; `E6_REPORT` ajoute 5 entrées après les entrées publiées inchangées, puis réexécution idempotente ; `E6_TEST` refusé sans confirmation, sans gel publié et avec un checkpoint modifié, sans lecture du test ; interruption simulée pendant la suppression de la 3ᵉ variante, puis reprise : 2 variantes réutilisées sans recalcul, étape `maps` inchangée (hash), une ligne de journal par variante ; nouvelle exécution refusée une fois E6 complète ; run journalisé sans résultat refusé. 9 figures produites par mode.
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

- **02/12/2026 : E1 clos.** `E1_REPORT` (00:04:56) puis gel publié (`152b464`), puis `E1_TEST` sur Colab (13:36, une seule exécution). Fichiers revus par Anasse et ChatGPT, puis vérifiés par Kiro sur les copies locales (`results/test_log.csv`, `results/E1_test_summary.json`) : 6 runs, aucun doublon, SHA-256 identiques au registre publié, 7 180 images par run, agrégats recalculés identiques, aucune information personnelle. Résultats **test** (moyenne ± écart-type d'échantillon sur 3 seeds) :

  | Modèle (lr) | Accuracy | Macro-F1 | AUROC macro | NLL | ECE |
  |---|---|---|---|---|---|
  | R18 (0,03) | 0,9324 ± 0,0051 | 0,9098 ± 0,0051 | 0,9942 ± 0,0013 | 0,348 ± 0,046 | 0,0428 ± 0,0054 |
  | DEIT (0,01) | 0,9558 ± 0,0043 | 0,9422 ± 0,0051 | 0,9961 ± 0,0020 | 0,212 ± 0,013 | 0,0309 ± 0,0028 |

  Bootstrap apparié (1 000 rééchantillonnages, graine 0), R18 − DEIT : macro-F1 −0,0324, IC 95 % [−0,0379 ; −0,0266] ; accuracy −0,0234, IC 95 % [−0,0270 ; −0,0194]. **D3 inchangé (M = DEIT, gelé avant le test).**

  Limites : (1) le bootstrap porte sur les images, qui ne sont pas indépendantes (7 180 patchs de 50 patients) ; ce n'est pas un intervalle au niveau patient, et il ignore la variabilité d'entraînement (3 seeds seulement). (2) Fort écart validation/test (macro-F1 ≈ 0,997–0,998 sur la validation, 0,91–0,94 sur le test) : la validation est tirée des mêmes lames que l'entraînement, alors que le test vient d'autres patients (décalage de domaine attendu, cahier des charges §7.1). (3) La comparaison au benchmark MedMNIST (ResNet-18 : 0,907 à 28×28, 0,909 à 224×224) est seulement descriptive : résolution, prétraitement et entraînement diffèrent. (4) Une seule comparaison d'architectures, sur un seul jeu de test.
- Session 9 (Phase 3, préparation) :
  - `src/train.py` : boucle d'une époque extraite dans `train_one_epoch` (paramètre `subset` pour les clients). Empreinte SHA-256 des poids d'un run CPU identique avant et après l'extraction.
  - `src/federated.py` : `fedavg` (moyenne pondérée par n_k, en float64), `run_fedavg` (4 clients séquentiels, SGD neuf à chaque round, lr cosinus d'E1 constant par round, générateur par (seed, époque locale, client), initialisation ImageNet, checkpoint et reprise par round, refus de reprise si la partition ou la configuration change, coûts : secondes par client, agrégation, validation, mémoire GPU, octets communiqués), `federated_validation` (statistiques suffisantes).
  - `tests/test_federated.py` : 8 tests. Total local : 46 réussis, 1 ignoré (GPU).
  - `notebooks/03_federated.ipynb` : `PILOT` par défaut (1 round sur `DIR05`, run `PILOT-E2-DIR05-s0`, projection du coût d'E2), `FULL_E2` verrouillé. Exécution à blanc sur CPU avec données synthétiques.

- **02/12/2026 : pilote FedAvg d'un round** (Anasse, Colab T4, commit `81f468a`, run `PILOT-E2-DIR05-s0`, DEIT lr 0,01, 4 clients séquentiels). Valeurs rapportées depuis `P3-pilot.json` (Drive, non inspecté par Kiro) : round 117,92 s, dont entraînement local 112,72 s (798 img/s, contre 755 img/s en E1), agrégation 0,03 s, validation fédérée 5,10 s ; pic GPU 3 390,4 Mio ; 176 837 088 octets communiqués par round. Validation après le round 1 (aucune décision) : accuracy 0,9133, macro-F1 0,9144. Projection E2 recalculée par Kiro à partir de ces mesures : IID 0,98 h + DIR05 0,98 h + ABL 0,32 h + LOCAL 0,33 h = 2,61 h brute, 3,40 h avec marge. Le checkpoint pilote est dans un dossier séparé et ne sera jamais repris par `FULL_E2`.

- **03/12/2026 : `FULL_E2` terminé** (Anasse, Colab T4 ; reprise de `E2-DIR05-s2` au round 4 ; incident AUROC de c2 corrigé avant c2/c3). 11 JSON revus par Anasse et ChatGPT, puis vérifiés par Kiro sur les copies téléchargées (`Downloads/E2-*.json`, non versionnées) : statut `complete`, DEIT lr 0,01, initialisation ImageNet, hash des partitions `IID`/`DIR05` identiques, rounds et époques attendus, schedule cosinus exact, 4 clients par round, communication 2 × K × 22,1 Mo par round, GPU T4. **Validation** (moyenne ± écart-type d'échantillon, 3 seeds ; métriques globales fédérées, identiques à la validation regroupée) :

  | Condition | Accuracy | Macro-F1 | NLL | ECE |
  |---|---|---|---|---|
  | CENT (= E1 DEIT) | 0,99733440 | 0,99728779 ± 0,00010442 | 0,00908740 | 0,00169410 |
  | IID | 0,99393576 ± 0,00066557 | 0,99377480 ± 0,00061470 | 0,01980758 | 0,00149302 |
  | DIR05 | 0,99363588 ± 0,00028856 | 0,99354086 ± 0,00026910 | 0,02064025 | 0,00213484 |

  `E2-ABL-DIR05-e2r5` (5 rounds × 2 époques, seed 0) : macro-F1 0,992725 (DIR05 seed 0 : 0,993639 ; ablation descriptive, un seed). Dispersion entre clients après le dernier round (modèle global sur chaque validation locale, macro-F1 sur classes présentes) : écart-type 0,005–0,009 en DIR05, 0,0007–0,0023 en IID. **Local-only** (chaque modèle sur sa propre validation locale ; non comparable aux métriques globales) : macro-F1 sur classes présentes c0 0,994249 ; c1 0,984924 ; c2 0,976080 ; c3 0,984239. Pour c2, la macro-F1 à 9 classes enregistrée est 0,867626 (classe 2 absente de sa validation) ; les deux valeurs sont conservées. Modèle de référence M_FL = `E2-DIR05-s0`, fixé par le protocole (D4, E4) : aucune règle de sélection en E2.
- **09/12/2026 : E3 close.** `E3_TEST` (Colab CPU, 00:12:17, commit `3554be2`), vérifié par Kiro sur `test_log (3).csv`, `E3_test_summary.json` et les 4 fichiers `E3_test_E3-*.json` (Downloads) : 26 lignes uniques, les 22 précédentes identiques au journal archivé ; 4 lignes E3 postérieures à la publication du gel (08/12 23:38:46 UTC), champ SHA-256 = empreinte des logits archivés = gel = copies locales ; fichiers par variante identiques au résumé ; M_FL-AT indisponible (raison consignée). **Recalcul indépendant** par Kiro à partir des logits archivés (vérification déterministe, aucun modèle exécuté, non journalisé) : toutes les métriques identiques à 1e-9 ; accuracy et ECE à T = 1 identiques aux résumés E1/E2 publiés. **Test** (7 180 images, T = 1 → T gelé) :

  | Variante | T | Accuracy | Macro-F1 | ECE | NLL | Brier | AURC |
|---|---|---|---|---|---|---|---|
  | R18 (`E1-R18-s0`) | 1,0211 | 0,93287 | 0,91014 | 0,04166 → 0,04105 | 0,3140 → 0,3090 | 0,11009 → 0,10977 | 0,007207 → 0,007197 |
  | DEIT = CENT (`E1-DEIT-s0`, compté une fois) | 1,2361 | 0,96003 | 0,94765 | 0,02885 → 0,02485 | 0,2111 → 0,1783 | 0,06825 → 0,06615 | 0,009135 → 0,009235 |
  | IID (`E2-IID-s0`) | 1,0035 | 0,96058 | 0,94880 | 0,02285 → 0,02277 | 0,1538 → 0,1534 | 0,06320 → 0,06317 | 0,007774 → 0,007780 |
  | **M*** (`E2-DIR05-s0`) | 1,0211 | 0,96351 | 0,95265 | 0,02116 → 0,02059 | 0,1429 → 0,1410 | 0,06079 → 0,06062 | 0,005474 → 0,005482 |
  | M_FL-AT (`E4-FLAT-DIR05-s0`) | 0,6170 | — | — | indisponible | indisponible | indisponible | indisponible |

  Revue experte de M* au seuil gelé τ = 0,9968 : couverture **79,35 %** (5 697 acceptées dont 46 erreurs ; 1 483 signalées dont 216 erreurs) ; accuracy des acceptées 99,19 % (risque 0,81 % contre 3,65 % sans abstention) ; 82,4 % des 262 erreurs signalées. Couverture par classe (test) : stroma 43,7 % (accuracy 81,5 %), debris 56,3 %, muscle lisse 63,3 %, background 100 %.

  Analyse :
  - **Baisse de couverture (90,13 % → 79,35 %)** : τ a été fixé sur une validation tirée des mêmes lames que l'entraînement, où les confiances sont presque saturées (10ᵉ percentile 0,9968). Sur le test (autres patients), le 10ᵉ percentile des confiances calibrées tombe à 0,9786 : le seuil gelé signale donc environ 21 % des images. La baisse est concentrée sur les classes les moins bien reconnues. C'est le comportement attendu d'un seuil gelé sous décalage de domaine ; τ n'est pas réajusté sur le test.
  - **Mauvaise calibration sur le test** : tous les modèles sont sur-confiants sur le test (M* : confiance moyenne 0,983 pour une accuracy de 0,964 ; ECE ≈ 10 × celle de la validation). Un T ajusté sur la validation (≈ 1 pour les modèles propres) ne peut pas corriger une sur-confiance due au décalage : gain relatif d'ECE de 2,7 % pour M*, 14 % pour DEIT (T = 1,24).
  - **Légère hausse de l'AURC (+0,000008 pour M*, +0,0001 pour DEIT)** : le temperature scaling conserve la classe prédite mais peut réordonner les confiances entre images, ce qui modifie marginalement l'ordre de rejet. L'effet est négligeable ; le temperature scaling ne vise pas l'AURC.
  - **Calibration et abstention sont deux bénéfices distincts** : la calibration améliore les probabilités (ECE, NLL, Brier) sans changer l'accuracy ni, pratiquement, le classement ; ici, son effet est faible. Le bénéfice de l'abstention vient du classement des confiances et du seuil : avec le même τ appliqué aux confiances non calibrées (T = 1), la couverture serait de 80,29 % et l'accuracy des acceptées de 99,15 %, presque identiques. La réduction du risque de 3,65 % à 0,81 % est donc due à l'abstention, pas au temperature scaling.
  - **Hypothèses** : H3a confirmée sur la validation, avec des gains faibles pour les modèles propres (T ≈ 1) et nets pour M_FL-AT. H3b confirmée en relatif (gains relatifs plus faibles sur le test), avec une mauvaise calibration résiduelle bien plus forte sur le test. H3c non confirmée telle que formulée : sur la validation, M_FL-AT a une ECE plus élevée que M_FL (0,064 contre 0,0025), car il est sous-confiant (T < 1), ce qui reste compatible avec « moins sur-confiant » (Grabinski et al., 2022) ; test indisponible.
  - **Limites** : un seed par variante ; couverture et risque calculés sur des images non indépendantes (50 patients) ; aucune validation clinique du seuil.
- **08/12/2026 : `E3_REPORT`** (Colab, 23:24:33, commit `12f6eec`), vérifié par Kiro sur `freeze (4).json` (SHA-256 `972c728c…afe29`), `E3_validation_summary.json`, `calibration.json` (Downloads) : 30 entrées uniques, les 24 précédentes identiques en valeur et en sérialisation au gel publié (`e337ed6`) ; 6 entrées E3 conformes au résumé (T, indice de grille, hash des checkpoints = gels E1/E2/E4, hash des logits de validation, hash des logits test archivés = copies locales et = gel E2 pour E1, τ). Validation (10 004 images, T=1 → T) :

  | Variante | T | Accuracy | ECE | NLL | Brier | AURC |
|---|---|---|---|---|---|---|
  | R18 (`E1-R18-s0`) | 1,0211 | 0,99860 | 0,00061 → 0,00061 | 0,00423 → 0,00423 | 0,00196 → 0,00196 | 0,00001 → 0,00001 |
  | DEIT = CENT (`E1-DEIT-s0`, compté une fois) | 1,2361 | 0,99720 | 0,00198 → 0,00120 | 0,01033 → 0,00962 | 0,00469 → 0,00453 | 0,00003 → 0,00003 |
  | IID (`E2-IID-s0`) | 1,0035 | 0,99410 | 0,00133 → 0,00122 | 0,01954 → 0,01954 | 0,00935 → 0,00935 | 0,00009 → 0,00009 |
  | **M*** (`E2-DIR05-s0`) | 1,0211 | 0,99380 | 0,00254 → 0,00231 | 0,02021 → 0,02020 | 0,00950 → 0,00949 | 0,00010 → 0,00010 |
  | M_FL-AT (`E4-FLAT-DIR05-s0`) | 0,6170 | 0,89954 | 0,06435 → 0,00959 | 0,28464 → 0,24921 | 0,14908 → 0,13847 | 0,01476 → 0,01490 |

  τ(M*) = 0,9968 (bin 9 968 sur 10 000) ; couverture obtenue 90,13 % (9 017 acceptées, 987 signalées ; 18 images dans l'intervalle du seuil) ; accuracy des acceptées 0,99989, erreur des signalées 0,0618. Lecture : sur la validation, les modèles propres sont déjà presque parfaitement calibrés (T ≈ 1) ; M_FL-AT est sous-confiant (T < 1) et sa calibration s'améliore nettement. Ces valeurs de validation sont optimistes (mêmes lames que l'entraînement) : le test (autres patients) dira si T ≈ 1 suffit. M_FL-AT : métriques test calibrées **indisponibles** (logits test propres non sauvegardés). Note de vérification : un recalcul local de la grille (NumPy 2.5.5) diffère d'1 ULP de celui de Colab (NumPy 2.4.6) à l'indice 184 ; sans effet, `E3_TEST` utilise le T gelé.
- **08/12/2026 : E3 approuvé et implémenté (CPU).** Décisions : M* = `E2-DIR05-s0` ; M_FL-AT calibré sur validation seulement, ses métriques test calibrées sont **indisponibles** (logits test propres non sauvegardés lors de l'interruption d'E4_TEST) ; CENT = réutilisation de `E1-DEIT-s0` (compté une fois). `src/calibration.py`, `tests/test_calibration.py` (9 tests), notebook 05. Constat pendant les tests : le temperature scaling ne modifie pas l'argmax (accuracy et macro-F1 inchangées) mais peut réordonner les confiances entre images, donc l'AURC est rapportée avant et après. Les logits de validation sont calculés en AMP, comme les logits test archivés.
- **08/12/2026 : E4 clos.** Reprise d'`E4_TEST` (Colab, commit `fef8ecc`, 00:15–00:42), vérifiée par Kiro sur `test_log (2).csv`, `E4_test_summary.json` et 3 fichiers `E4_test_E4-ATK-*.json` (Downloads ; le fichier de `E4-ATK-E4-FLAT-DIR05-s0` n'a pas été téléchargé, il reste sur Drive ; ses résultats figurent dans le résumé) : 22 lignes uniques, les 18 précédentes inchangées ; 5 lignes E4, toutes postérieures à la publication du gel (06/12 22:23:48 UTC), SHA-256 = gel ; configurations d'attaque = gel ; 7 180 images ; valeurs du journal = résumé ; fichiers par run = résumé. **Provenance du test propre de M_FL-AT** : journal du 06/12/2026 22:31:08 (commit `4180f96`), accuracy 0,887604, macro-F1 0,846858, AUROC 0,990482 ; NLL, ECE et matrice de confusion non conservées (interruption), non recalculées. Résultats **test** (accuracy) :

  | Modèle | Propre | FGSM 1 / 2 / 4 / 8 / 16 | PGD-10 1 / 2 / 4 / 8 / 16 |
|---|---|---|---|
  | M_FL `E2-DIR05-s0` | 0,9635 | 0,525 / 0,421 / 0,339 / 0,271 / 0,227 | 0,201 / 0,023 / 0,000 / 0,000 / 0,000 |
  | M_FL-AT `E4-FLAT-DIR05-s0` | 0,8876 | 0,840 / 0,788 / 0,668 / 0,448 / 0,214 | 0,839 / 0,785 / 0,642 / 0,338 / 0,016 |
  | E1-R18-s0 | 0,9329 | 0,385 / 0,318 / 0,328 / 0,209 / 0,187 | — |
  | E1-DEIT-s0 | 0,9600 | 0,560 / 0,489 / 0,395 / 0,272 / 0,202 | — |

  Conclusions et limites : H4a confirmée (M_FL s'effondre sous PGD dès 2/255 ; PGD plus fort que FGSM). H4b confirmée sur le test : M_FL-AT gagne 64 points sous PGD-10@4, au prix de 7,6 points d'accuracy propre (macro-F1 0,9527 → 0,8469). H4c : contrôles d'alerte satisfaits pour M_FL et M_FL-AT (PGD ≤ FGSM à 4/255, décroissance avec ε) ; PGD-10@16 ≈ 0 pour M_FL-AT, ce qui ne suggère pas de masquage de gradient. La courbe FGSM d'E1-R18 n'est pas monotone (0,318 à 2/255, 0,328 à 4/255) : FGSM en un pas n'est pas garanti monotone ; avertissement descriptif, sans conséquence. Robustesse empirique uniquement (FGSM, PGD-10, 1 restart), sans certification ni attaque adaptative ; un seul seed. **M* reste `E2-DIR05-s0`** (D6, gelé avant le test).
- **E4_REPORT (validation uniquement)**, vérifié par Kiro sur `freeze (3).json` (SHA-256 `a7ba0de7…7beee4`) et `E4_validation_summary.json` (Downloads) : 24 entrées uniques ; les 18 entrées E1/E2 sont identiques en valeur et en sérialisation JSON au gel publié (`cf59bf1`) ; 6 entrées E4 conformes (configuration d'attaque égale à `protocol_grid`, hash sources égaux aux gels E1/E2, règle d'effondrement recalculée identique, D6 recalculé identique). Validation (attaques FP32, graine 0, fédérée sur `DIR05`) : M_FL FGSM@4 0,418, PGD-10 à 2/4/8 : 0,024 / 0,000 / 0,000 ; M_FL-AT FGSM@4 0,704, PGD-10 0,814 / 0,673 / 0,305 ; contrôles d'alerte satisfaits pour les deux modèles ; PGD renforcé non nécessaire. **D6 : M* = M_FL = `E2-DIR05-s0`** (critère propre échoué, critère PGD satisfait). Le SHA-256 de `last.pt` n'a pas été recalculé par Kiro (fichier sur Drive) ; la réexécution du 06/12 a recalculé ce hash et vérifié l'égalité stricte avec l'entrée du 05/12 (`assert prev == items`), et `E4_TEST` le revérifiera avant tout accès. **Écart de dates** : les entrées E4 datent de la première exécution d'`E4_REPORT` (05/12/2026 02:48:40) ; le résumé est réécrit à chaque exécution et date de la seconde (06/12/2026 21:59:26). La seconde exécution a trouvé des entrées strictement identiques (mêmes hash, mêmes résultats d'attaque à graine fixe, même décision) et ne les a pas modifiées : réutilisation idempotente attendue, horodatages conservés.
- **05/12/2026 : `FULL_E4` terminé** (Anasse, Colab T4, `meta.commit` = `109ff34`, aucune reprise, terminé 01:44:29). `E4-FLAT-DIR05-s0.json` vérifié par Kiro (Downloads, non versionné) : configuration attendue (DEIT, lr 0,01, ImageNet, `adv` = FGSM-RS ε 4/255, α 1,25 ε, AMP, suivi 1 000 images, 10 pas, graine 0), partition `DIR05` identique, 10 rounds, schedule cosinus exact, validation fédérée sur 10 004 images. Validation propre par round (macro-F1) : 0,441 ; 0,730 ; 0,805 ; 0,835 ; 0,858 ; 0,878 ; 0,900 ; 0,889 ; 0,901 ; 0,902. Suivi PGD-10@4 : 0,305 → 0,699 (max 0,701 au round 9). Entraînement 2 478,3 s, pic 4 940 Mo. **Règle d'effondrement** : baisse 0,701 − 0,699 = 0,2 point ≤ 5 points → `last.pt` (pas de choix rétrospectif de `best_pgd.pt`).
  - **D6, critère propre** : M_FL (`E2-DIR05-s0`) 0,9936392841 contre M_FL-AT 0,9024168452. Les deux valeurs sont directement comparables : même fonction (`federated_validation` → `metrics_from_stats`), même validation officielle complète (10 004 images) répartie sur les mêmes 4 validations locales `DIR05` (3 590 / 1 338 / 2 348 / 2 728), dernier checkpoint dans les deux cas, même macro-F1 à 9 classes. Perte = 9,12 points > 2 points : le critère propre échoue, donc **M* = M_FL quel que soit le gain PGD** (règle D6 inchangée). `E4_REPORT` calculera et gèlera formellement ce résultat ; il reste nécessaire pour mesurer la robustesse sur validation et figer la configuration de test.
  - **Incident de provenance** : le JSON porte `experiment` = « E2 » alors que `meta.experiment` = « E4 » et que le commit `109ff34` contient la correction. Cause : la session Colab avait déjà importé `src.federated` et `src.robustness` (pilote à `73b7033`) ; `git pull` a mis à jour les fichiers, pas les modules en mémoire. FULL_E4 a donc tourné avec le code de `73b7033` pour ces deux modules : seules différences, le champ `experiment` et la garde NaN. Aucune perte ni accuracy non finie dans l'historique (un gradient NaN aurait propagé des NaN aux poids) : la garde n'aurait rien changé. Méthodologie inchangée ; le fichier n'est pas modifié. Correction : le notebook 04 purge les modules `src` avant import et enregistre l'empreinte SHA-256 des fichiers `src` dans `meta.src_sha256`.
  - **PGD renforcé** : il ne sert qu'à lever une alerte pour D6. Le critère propre échouant déjà, il ne peut pas changer M*. `E4_REPORT` le saute dans ce cas (sans `RUN_STRENGTHENED`) et conserve l'alerte éventuelle comme réserve sur les conclusions de robustesse (H4c). Si le critère propre était satisfait, une alerte bloquerait toujours `E4_REPORT` jusqu'à approbation.
- **05/12/2026 : pilote E4** (Anasse, T4, commit `73b7033`, run `PILOT-E4-FLAT-DIR05-s0`, arrêté après le round 1). Valeurs vérifiées par Kiro dans `P4-pilot.json` et `PILOT-E4-FLAT-DIR05-s0.json` (Downloads, non versionnés) : round 269,78 s (entraînement 230,94 s, soit 2,05 × le round propre du pilote E2, cohérent avec 2 passes avant-arrière par pas ; suivi PGD 34,10 s ; validation fédérée ≈ 5 s) ; pic 4 919 Mo ; FGSM FP32 2,29 s et PGD-10 FP32 17,69 s pour 512 images (289 gradients d'image/s) ; projection recalculée identique (entraînement 0,749 h + 1 481 848 passes d'attaque / 289,4 = 1,423 h ; 2,17 h brute, 2,82 h avec marge). Après le round 1 : validation accuracy 0,508, macro-F1 0,441 ; suivi (1 000 images) propre 0,524, PGD-10@4 0,312 ; accuracy d'entraînement sur batches adversariaux 0,38–0,63 selon le client. **Diagnostic de la macro-F1 basse** : relecture du code (attaque dans l'espace [0, 1] avant la normalisation interne ; δ₀ ~ U(−ε, ε) ; pas 1,25 ε puis projection sur [−ε, ε] et [0, 1] ; initialisation ImageNet ; perte = entropie croisée sur l'exemple adversarial seul, conformément au protocole ; lr 0,01 au round 1 du schedule à 10 rounds) et contrôles CPU : ‖δ‖∞ = 4/255 exactement ; avec ε = 0, l'entraînement FGSM-RS de DeiT est identique à l'entraînement propre ; sur 12 pas réels (360 images), l'entraînement FGSM-RS donne une accuracy propre plus basse que l'entraînement propre (0,23 contre 0,68). Conclusion : chute attendue de l'entraînement adversarial pur dès le premier round (objectif plus difficile, partant d'un modèle très vulnérable : 0 % sous PGD-10@4), et non un défaut détecté ; à suivre sur les 10 rounds sans changer d'hyperparamètre. Corrections justifiées : (a) garde NaN sur les gradients d'entrée (débordement fp16 possible ; aucun effet si les gradients sont finis) ; (b) champ `experiment` des runs adversariaux : « E4 » (ou `meta.experiment`) au lieu de « E2 » codé en dur ; le JSON pilote déjà écrit sur Drive garde « E2 » (non modifié) ; (c) règle d'effondrement codée et vérifiée (`select_at_checkpoint`). Constat annexe : avec ResNet-18 (BatchNorm), la passe d'attaque en mode entraînement met à jour les statistiques BatchNorm ; sans effet pour E4 (DeiT n'a pas de BatchNorm), à signaler si l'entraînement adversarial était appliqué à R18.
- Session 13 (04/12/2026, Phase 4) : décisions approuvées (seuils D6 ; AMP pour FGSM-RS ; FP32 pour l'évaluation ; identifiants d'attaque distincts `E4-ATK-*`). Implémentation CPU : `src/robustness.py`, option `adv` de `run_fedavg`, `batch_transform` de `train_one_epoch`, verrou du test factorisé, `tests/test_robustness.py` (17 tests), notebook 04. Empreintes SHA-256 des poids d'un run FedAvg propre et d'un run `fit` identiques avant et après les modifications. 67 tests réussis, 1 ignoré. Exécution à blanc des 4 modes du notebook 04 (données, checkpoints et gel synthétiques) : verrous et accès unique vérifiés.
- Session 11 : modes `E2_REPORT` et `E2_TEST` du notebook 03 (voir `ROADMAP.md`). Exécution à blanc avec les 11 JSON réels (validation) et des checkpoints, logits E1 et test synthétiques : agrégats identiques aux valeurs revues ; gel E2 idempotent et ajouté après les 6 entrées E1 inchangées ; `E2_TEST` refusé sans confirmation, sans gel GitHub, en cas de second accès et si les logits E1 ont changé. 50 tests réussis, 1 ignoré (GPU).

- **04/12/2026 : E2 clos.** `E2_TEST` exécuté une fois (Colab, 10:09, commit `cf59bf1`, après la publication du gel le 03/12 15:35:46 UTC). Fichiers revus par Anasse et ChatGPT, puis vérifiés par Kiro sur les copies téléchargées : 11 runs E2, SHA-256 identiques au gel, 7 180 images, accuracy et macro-F1 recalculées à partir de `E2_test_logits.npz` identiques au résumé et au journal, agrégats cohérents, 6 lignes E1 du journal inchangées (17 lignes au total). `E2_test_summary.json` et `test_log.csv` versionnés ; logits sur Drive. **Test** (moyenne ± écart-type d'échantillon) :

  | Condition | Runs | Accuracy | Macro-F1 | AUROC | NLL | ECE |
  |---|---|---|---|---|---|---|
  | CENT (E1 DEIT, logits gelés) | 3 | 0,9558 ± 0,0043 | 0,9422 ± 0,0051 | 0,9961 | 0,212 | 0,0309 |
  | IID | 3 | 0,9586 ± 0,0018 | 0,9470 ± 0,0016 | 0,9968 | 0,159 | 0,0227 |
  | DIR05 (M_FL = s0 : 0,9527) | 3 | 0,9602 ± 0,0029 | 0,9490 ± 0,0031 | 0,9974 | 0,148 | 0,0224 |
  | LOCAL (c0–c3) | 4 | 0,9290 ± 0,0314 | 0,8980 ± 0,0548 | 0,9944 | 0,247 | 0,0338 |
  | ABL (5 × 2) | 1 | 0,9648 | 0,9535 | 0,9970 | 0,137 | 0,0195 |

  Bootstrap apparié **au niveau image** (1 000, graine 0), macro-F1 : CENT−IID −0,0048 [−0,0080 ; −0,0016] ; CENT−DIR05 −0,0068 [−0,0102 ; −0,0035] ; IID−DIR05 −0,0020 [−0,0040 ; +0,0002] ; DIR05−LOCAL +0,0510 [+0,0476 ; +0,0544].

  Conclusions et limites : (1) Sur le test externe, FedAvg n'est pas inférieur au centralisé ; il est même légèrement meilleur (≈ 0,5–0,7 point), à l'inverse de la validation (−0,35 point). H2a est confirmée, H2b (DIR05 inférieur au centralisé) n'est pas confirmée sur le test. Explication plausible, non testée : la réinitialisation du momentum et la moyenne des modèles régularisent face au décalage de domaine. (2) IID et DIR05 ne se distinguent pas (IC contenant 0). (3) H2c confirmée : le modèle fédéré DIR05 dépasse nettement les modèles locaux (+5,1 points). Échec de généralisation local : rappel adipose 0,62 pour c1 (8 images d'entraînement), rappel debris 0,05 pour c2 (5 images) ; c0 et c3, mieux couverts, restent proches du centralisé. (4) Les IC portent sur les images (7 180 patchs de 50 patients, non indépendants) et ignorent la variabilité d'entraînement (3 seeds) : ce ne sont pas des IC au niveau patient ; les écarts de 0,5 point restent à interpréter avec prudence. (5) L'ablation (1 seed) est seulement descriptive. (6) Partitions synthétiques (label skew), sans décalage réel entre centres ; aucune garantie formelle de confidentialité. (7) D3 et D4 inchangés : M_FL = `E2-DIR05-s0`.

## Tâche en cours
Exécution du pilote E6 (`PILOT`, Colab CPU, 18 images de validation, commit `bf6427a`), autorisée le 10/12/2026, par Anasse, puis revue du benchmark. Le statut `insufficient_pairs` y est attendu (6 images pour le sanity check). Aucun accès au test, aucun GPU, ni `E6_REPORT`, ni `E6_TEST`, ni E5 à cette étape. Le pilote mesure la durée, la mémoire et la faisabilité ; ses valeurs scientifiques (validation) ne modifient pas les critères approuvés.

## Prochaine tâche
1. Revue du benchmark `PILOT` ; après approbation, `E6_REPORT` et publication du gel E6 ; puis, après approbation, `E6_TEST`, vérification et clôture d'E6 et de la Phase 5.
2. Ensuite : Phase 6 (E5, CPU uniquement), Phase 7 (application et tableau de bord), Phase 9 (rapport).

## Décisions en attente
- **D15** : confirmation par l'enseignant que T4 est couvert sans CLIP/VLM. CLIP n'est pas implémenté.
- **D14** : jour exact du rendu en décembre 2026.
- **D9 / T13** : go/no-go après la Phase 7 (inchangé).

## Blocages connus
- D15 non confirmée.
- Disponibilité du GPU Colab gratuit (quota déjà atteint une fois) : la reprise sur checkpoint limite la perte à une époque en cours.

## Budget de calcul
**Niveau N0 approuvé le 22/11/2026.** ≈ 191,6 U (protocole §9). Avec M = DEIT : projection totale 8,28 h (marge 30 % incluse), contingence PGD renforcé +2,4 h. Consommé : pilote et recherche du lr (12 U, ≈ 0,4 h) ; E1 (60 U, ≈ 1,844 h d'entraînement mesuré, contre 1,91 h projetées avec validation) ; test E1 (inférence, quelques minutes). Mis à jour le 09/12/2026 (**estimation** : Colab ne fournit pas de journal de consommation, et seuls FULL_E4 et E1/E2 ont des durées mesurées). Consommé ≈ 5,74 h jusqu'à FULL_E4 ; `E4_REPORT` exécuté deux fois (05/12 et réexécution idempotente du 06/12), ≈ 2 × 0,60 h ; `E4_TEST` : exécution interrompue du 06/12 (durée inconnue, au plus ≈ 0,4 h) puis reprise du 08/12 (≈ 0,8 h, d'après les horodatages du journal) ; `E3_REPORT` ≈ 0,05 h ; `E3_TEST` sur CPU. **Total consommé ≈ 7,8 à 8,2 h** pour 8,28 h approuvées. Reste : E6 sur Colab CPU (0 h GPU prévue ; durée CPU à mesurer par le pilote de validation, aucune estimation GPU présentée comme une mesure) ; E5 sur CPU uniquement. Le total final devrait rester proche de N0, avec un dépassement possible de l'ordre de 0,1 h dû à la double exécution d'`E4_REPORT` et à l'interruption d'`E4_TEST`. Aucune réduction de protocole n'est proposée.

## Dernière expérience validée
**E3 complète** (09/12/2026) : T et τ gelés sur la validation, gel publié (`3554be2`), métriques test calculées une fois à partir des logits archivés. E1, E2 et E4 sont également closes. Preuves versionnées dans `results/` (gel, journal, résumés de validation et de test).

## Décisions de projet actées
- Spécifications v0.2 approuvées le 22/11/2026, v0.3 pour la clarification de D6.
- Phase 1 approuvée le 22/11/2026.
- Pilote GPU validé et **budget N0 approuvé** le 22/11/2026 (aucune réduction d'époques, de seeds ni de résolution).
- **lr gelés le 29/11/2026 : R18 = 0,03 ; DEIT = 0,01** (règle §4.1, validation uniquement). Ne pas les modifier sans approbation explicite.
- **D3, 30/11/2026 : modèle de pipeline M = DeiT-Tiny** (écart de macro-F1 de validation 0,107 point ≤ 1 point). ResNet-18 = baseline CNN. Irrévocable vis-à-vis des résultats de test.
- **D4** : M_FL = `E2-DIR05-s0` (référence fixée par le protocole, sans sélection).
- **D6, seuils approuvés le 04/12/2026** (2 et 5 points, validation uniquement) ; règle d'effondrement appliquée (`last.pt`) ; **M* = `E2-DIR05-s0`**, gelé le 05/12/2026 avant tout accès test E4. PGD renforcé non exécuté (aucune alerte).
- **E3, 08/12/2026** : T par variante et τ(M*) = 0,9968 gelés ; CENT = `E1-DEIT-s0` compté une fois ; M_FL-AT calibré sur validation seulement, métriques test calibrées indisponibles (logits non sauvegardés).
- **10/12/2026** : clôture d'E3 au commit `78f041b` ; Phase 5 ouverte jusqu'à la clôture d'E6 ; ordre E1 → E2 → E4 → E3 → E6 → E5 (E5 obligatoire, thème T12) ; **E6 : inclusion de M_FL-AT, FP32, CPU Colab prioritaire sous réserve du benchmark de validation, tout recours au GPU soumis à approbation séparée, protocole N0 intégral**. E6 n'est pas utilisée pour reconstruire les métriques E3 manquantes de M_FL-AT ni pour répéter son évaluation propre E4 : aucune métrique de calibration n'est tirée d'E6, et son accuracy sur les 900 images est une référence propre à E6.
- **E6, critères approuvés le 10/12/2026, avant tout pilote et toute lecture de résultat réel** (codés dans `E6_CONFIG`, empreinte `7c1d4e10…d4326` ; gelés par `E6_REPORT`) :
  - **H6b (clarifiée)** : le Spearman signé (protocole) est conservé et rapporté (moyenne, médiane, IC 95 %), avec la moyenne des |Spearman| par image (IC bootstrap 95 %, médiane). H6b est soutenue, pour chaque variante, si au moins 80 des 100 corrélations sont exploitables et si la borne haute de l'IC de la moyenne des |Spearman| (grille native) est **strictement < 0,5**. Le seuil 0,5 est un seuil opérationnel fixé a priori pour ce projet, pas une norme universelle. Le critère sur la valeur absolue évite de lire une forte corrélation négative comme faible, et d'annuler des corrélations de signes opposés. Sont rapportés : cartes constantes (entraînées et randomisées), cartes randomisées non finies, corrélations indéfinies, paires utilisées.
  - **`H6B_MIN_PAIRS` = 80 sur 100, confirmé officiellement le 10/12/2026 avant toute consultation des résultats du pilote** : choix méthodologique opérationnel fixé a priori ; en dessous, statut `insufficient_pairs` (H6b non démontrée). Valeur déjà présente dans le code au commit `bf6427a` : ni l'implémentation ni `E6_CONFIG` (empreinte `7c1d4e10…d4326`) ne changent. Les exclusions et leurs causes seront documentées pour chaque variante dans le rapport E6 : comptes du résumé (cartes entraînées constantes, cartes randomisées constantes ou non finies, corrélations indéfinies, paires utilisées) et, image par image, indicateurs sauvegardés dans `maps.npz` (`constant`, `n_nonfinite`) et `sanity.npz` (`random_constant`, `random_n_nonfinite`, `spearman_native`).
  - DeiT : suppression et sanity check sur le rollout ; attention brute analysée, non utilisée pour la suppression.
  - Unité de suppression : position de pixel 64×64 (3 canaux), k = 410 / 1 024 / 2 048 ; égalités départagées par une permutation fixe par image ; 5 ordres aléatoires partagés par les 4 variantes ; contrôle = moyenne des 5 tirages, appariée par image.
  - Planche : règle déterministe fondée sur la seule correction et l'acceptation de M* (logits test archivés, T et τ gelés), jamais sur l'aspect des cartes.
  - Entropie : ligne CLS restreinte aux 196 patchs, renormalisée, en nats et normalisée par log 196 ; ligne complète et masse CLS→CLS rapportées à part.
  - Grad-CAM sur le logit (indépendant de T) ; T sert au score de suppression.
  - Randomisation : même architecture reconstruite sans poids pré-entraînés (initialisation timm, graine 0, copie neuve, BatchNorm remis à 0/1) ; même classe cible pour Grad-CAM.
  - Agrégation : bootstrap au niveau image (1 000, graine 0, IC percentile 95 %) ; pour H6c, chaque image est rééchantillonnée avec son profil complet de 12 couches. H6a (4 variantes), H6b (4 variantes) et H6c (3 variantes DeiT, pas R18) sont lues séparément par variante. Les IC décrivent la variabilité au niveau patch, pas une incertitude au niveau patient. Comparaisons DEIT − M_FL et M_FL − M_FL-AT exploratoires (IC seulement).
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
| 03/12/2026 15:22:19–20 (Colab, `E2_REPORT`) | E2 (11 runs + comparaison) | 11 entrées `E2-*` (DEIT, lr 0,01, seed, condition, SHA-256 du checkpoint, hash de partition, contrôles de validation réussis) et `E2-comparison` (M_FL = `E2-DIR05-s0` fixé par D4/E4 ; CENT = `E1-DEIT-s{0,1,2}` via `E1_test_logits.npz`, SHA-256 `07e5313f…22212b` ; comparaisons CENT−IID, CENT−DIR05, IID−DIR05, DIR05−LOCAL ; bootstrap apparié au niveau image, 1 000, graine 0). Les 6 entrées E1 sont inchangées. Publié sur GitHub avant tout accès test E2 | `aeec26c` (code) ; publication : commit qui introduit cette ligne |
| 05/12/2026 02:48:40 (Colab, `E4_REPORT`, commit `31f36c7`) | E4 (6 entrées) | `E4-FLAT-DIR05-s0` (`last.pt`, SHA-256 `61620501…69e8b2`, règle d'effondrement : baisse 0,2 point), `E4-ATK-E2-DIR05-s0` et `E4-ATK-E4-FLAT-DIR05-s0` (FGSM et PGD-10 à ε ∈ {1, 2, 4, 8, 16}/255), `E4-ATK-E1-R18-s0` et `E4-ATK-E1-DEIT-s0` (FGSM seul), tous en FP32, graine 0, hash = gels E1/E2 ou E4 ; `E4-decision` (D6 : perte propre 0,0912 > 0,02, gain PGD 0,6727 ≥ 0,05, pas d'alerte → M* = `E2-DIR05-s0`). Publié sur GitHub avant tout accès test E4 | publication : commit qui introduit cette ligne |
| 08/12/2026 23:24:33 (Colab, `E3_REPORT`, commit `12f6eec`) | E3 (6 entrées) | T par variante (grille de 400 valeurs, NLL de validation pondérée par images), ECE 15 bins, hash des checkpoints, des logits de validation (`E3_val_logits.npz`) et des logits test archivés ; τ(M*) = 0,9968, couverture 90,13 % ; `E3-E4-FLAT-DIR05-s0` sans test (logits non sauvegardés) ; `E3-decision` (M* = `E2-DIR05-s0`, CENT = `E1-DEIT-s0`). Publié avant tout accès test E3 | publication : commit qui introduit cette ligne |

## Journal des évaluations sur le test
`results/test_log.csv` (copie de `MyDrive/MediTrust/results/test_log.csv`) : 26 lignes, une par run, aucune répétition (6 E1 ci-dessous, 02/12/2026 ; 11 E2 du 04/12/2026, commit `cf59bf1` ; 5 E4 du 06/12 et du 08/12/2026, commits `4180f96` et `fef8ecc` ; 4 E3 du 09/12/2026, commit `3554be2`, dont le champ SHA-256 contient l'empreinte des logits archivés ; E2, E4 et E3 détaillées dans « Travail réalisé ») :

| Date (Colab) | Run | Commit | Accuracy | Macro-F1 | SHA-256 = gel |
|---|---|---|---|---|---|
| 02/12/2026 13:36:12 | E1-R18-s0 | 152b464 | 0,932869 | 0,910145 | oui |
| 02/12/2026 13:36:15 | E1-R18-s1 | 152b464 | 0,927019 | 0,904629 | oui |
| 02/12/2026 13:36:18 | E1-R18-s2 | 152b464 | 0,937187 | 0,914756 | oui |
| 02/12/2026 13:36:21 | E1-DEIT-s0 | 152b464 | 0,960028 | 0,947648 | oui |
| 02/12/2026 13:36:24 | E1-DEIT-s1 | 152b464 | 0,951393 | 0,937673 | oui |
| 02/12/2026 13:36:27 | E1-DEIT-s2 | 152b464 | 0,955850 | 0,941262 | oui |

Toutes les évaluations sont postérieures au gel (02/12/2026 00:04:56) et à sa publication sur GitHub (commit `152b464`, 00:20:40 UTC).

## Déviations au protocole
Aucune.

## Incidents
- 22/11/2026, pilote GPU (`LR-R18-lr0.01-s0`) : la reprise après l'interruption volontaire de l'époque 1 a échoué (`TypeError: RNG state must be a torch.ByteTensor`). Cause : le checkpoint était chargé avec `map_location=<cuda>`, ce qui déplaçait aussi l'état RNG CPU sur le GPU. Correction : chargement sur CPU, l'état RNG CUDA étant désormais aussi sauvegardé et restauré. Test de régression ajouté (`test_resume_rng_state_stays_on_cpu`, et `test_interrupt_resume_on_gpu` exécuté sur Colab). Le checkpoint de l'époque 1, déjà écrit, est intact et réutilisable. Méthodologie inchangée.
- 02/12/2026, `FULL_E2` (9 runs sur 11 terminés) : `E2-LOCAL-DIR05-c2` a échoué à sa première validation (`ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'`). Cause : la validation locale du client 2 de `DIR05` ne contient aucune image de la classe 2 (debris : 0 sur 2 348), et `roc_auc_score(..., multi_class='ovr')` exige que toutes les colonnes soient présentes dans les étiquettes. Correction (`src/evaluate.py`, `ovr_auroc`) : AUROC un-contre-tous calculée classe par classe avec la correspondance fixe à 9 classes ; une classe sans positif ou sans négatif reçoit `None` (`auroc_per_class`, `auroc_undefined_classes`) ; `auroc_macro` garde la définition d'E1 et vaut `None` si une classe est indéfinie ; `auroc_macro_present` donne la moyenne sur les classes définies. Accuracy, macro-F1 (9 classes), NLL, ECE et matrice de confusion inchangées. Le checkpoint n'étant écrit qu'après la validation, aucune époque de c2 n'avait été enregistrée : c2 repart de l'époque 0 (≈ 30 s perdues). Les 9 runs terminés et leurs checkpoints sont intacts. Méthodologie inchangée. Note pour le rapport E2 : la macro-F1 de `fit` est calculée sur les 9 classes ; pour les runs `E2-LOCAL`, la macro-F1 sur les classes présentes (protocole §1.3) sera recalculée à partir des matrices de confusion enregistrées, sans réentraînement.

- 06–07/12/2026, `E4_TEST` : le quota Colab a interrompu l'exécution après l'évaluation propre de M_FL-AT. Journal Drive (`test_log (1).csv`, vérifié par Kiro) : 18 lignes, les 17 lignes E1/E2 inchangées, plus `E4-FLAT-DIR05-s0` (06/12/2026 22:31:08, commit `4180f96`, après la publication du gel E4 à 22:23:48 UTC ; SHA-256 = gel ; accuracy 0,887604, macro-F1 0,846858, AUROC 0,990482). Aucune ligne `E4-ATK-*`, pas de `E4_test_summary.json`. Les autres métriques propres de M_FL-AT (NLL, ECE, matrice de confusion) n'ont pas été sauvegardées ; elles ne sont pas recalculées, car une interruption d'infrastructure n'est pas un défaut de code (protocole §7.1, règle 6). Correction (`notebooks/04_robustness.ipynb`) : `E4_TEST` reprenable. Les identifiants déjà journalisés sont conservés sans nouvel accès ; chaque évaluation est sauvegardée aussitôt dans `E4_test_<id>.json` ; une attaque journalisée sans fichier sauvegardé bloque l'exécution ; le verrou anti-répétition reste actif. Méthodologie inchangée.

## Risques techniques suivis
- **E6, limites d'interprétation à reporter dans le rapport** : l'attention n'est pas une explication causale et le rollout n'est pas spécifique à la classe ; Grad-CAM a une résolution de 7×7 ; la suppression crée des images hors distribution (couleur moyenne), ce qui affecte aussi le contrôle aléatoire ; aucune explication n'est validée par un pathologiste ; les résultats portent sur des patchs, pas sur des diagnostics de patients ; IC au niveau image (patchs non indépendants, identifiants patients indisponibles) ; un seul seed par variante. CR8 est satisfait par la rigueur, quel que soit le sens des résultats.
- **Tableau QR0, cellules indisponibles** : métriques test calibrées de M_FL-AT (logits test propres non sauvegardés, non reconstruits par E6) ; cellules INT8 de M* jusqu'à E5. Nuance H3b : gains relatifs plus faibles sur le test, avec une mauvaise calibration résiduelle bien plus forte. Rien n'est réexécuté pour ces points.
- L'export ONNX utilise l'exportateur TorchScript (`dynamo=False`), déclaré obsolète par PyTorch 2.15 mais fonctionnel. À revérifier en Phase 6 ; repli : exportateur `torch.export`.
- Données d'entraînement placées sur le GPU (uint8, ≈ 1,1 Go) pour éviter le goulot CPU de Colab ; la mémoire GPU maximale sera mesurée par le pilote.

## Procédure de reprise de session
1. Lire ce fichier.
2. Consulter `ROADMAP.md` (première case non cochée de la phase courante).
3. Relire les sections pertinentes du cahier des charges et du protocole.
4. Reprendre la prochaine tâche sans refaire le travail validé.
5. En fin de session, mettre à jour ce fichier : date, travail réalisé avec preuve, tâche suivante, décisions, gels, déviations, blocages.
