# Tableau QR0

Généré par `scripts/build_qr0.py` à partir des seuls fichiers JSON listés en fin de document (aucun modèle, aucun jeu de données, aucune inférence). Chaque ligne donne la valeur de la graine 0 ; la ligne « moyenne sur 3 graines » donne la moyenne ± écart-type des graines 0 à 2 quand elle existe. Les valeurs complètes et leurs sources sont dans `QR0_table.json`.

Marques : ᶜ calculé par formule, ˢ structurel (conséquence du scénario, pas une mesure), ʰ repris d'une autre cellule, — indisponible (motif numéroté). Entre crochets : IC 95 %. M* = `E2-DIR05-s0`.

## Performance

*Périmètre :* Test, 7 180 images. AUROC exacte (scikit-learn) distinguée de l'approximation par histogramme.

| Indicateur | E2-CENT | E2-IID | E2-DIR05 (M_FL = M*) | M_FL-AT | M* INT8 dynamique | M* FP32 ONNX (comparaison) |
|---|---|---|---|---|---|---|
| Accuracy | 96,00 % | 96,06 % | 96,35 % | 88,76 % | 96,21 % | 96,35 % |
| Accuracy · moyenne sur 3 graines | 95,58 % ± 0,43 | 95,86 % ± 0,18 | 96,02 % ± 0,29 | — ⁽1⁾ | — ⁽1⁾ | — ⁽1⁾ |
| Macro-F1 | 94,76 % | 94,88 % | 95,27 % | 84,69 % | 95,07 % | 95,27 % |
| Macro-F1 · moyenne sur 3 graines | 94,22 % ± 0,51 | 94,70 % ± 0,16 | 94,90 % ± 0,31 | — ⁽1⁾ | — ⁽1⁾ | — ⁽1⁾ |
| AUROC macro exacte | 99,38 % | 99,61 % | 99,72 % | 99,05 % | 99,72 % | 99,72 % |
| AUROC macro exacte · moyenne sur 3 graines | 99,61 % ± 0,20 | 99,68 % ± 0,07 | 99,74 % ± 0,02 | — ⁽1⁾ | — ⁽1⁾ | — ⁽1⁾ |
| AUROC macro (approximation par histogramme) | 98,97 % | 99,30 % | 99,36 % | — ⁽2⁾ | — ⁽2⁾ | — ⁽2⁾ |

*Sources :*

- **Accuracy** — E2-CENT : `results/E1_test_summary.json` · `per_run.E1-DEIT-s0.accuracy` ; E2-IID : `results/E2_test_summary.json` · `per_run.E2-IID-s0.accuracy` ; E2-DIR05 (M_FL = M*) : `results/E2_test_summary.json` · `per_run.E2-DIR05-s0.accuracy` ; M_FL-AT : `results/E4_test_summary.json` · `m_fl_at_clean.accuracy` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.metrics.accuracy` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.metrics.accuracy` ; E2-CENT (moy.) : `results/E2_test_summary.json` · `aggregates.CENT.accuracy.mean` ; E2-IID (moy.) : `results/E2_test_summary.json` · `aggregates.IID.accuracy.mean` ; E2-DIR05 (M_FL = M*) (moy.) : `results/E2_test_summary.json` · `aggregates.DIR05.accuracy.mean`.
- **Macro-F1** — E2-CENT : `results/E1_test_summary.json` · `per_run.E1-DEIT-s0.macro_f1` ; E2-IID : `results/E2_test_summary.json` · `per_run.E2-IID-s0.macro_f1` ; E2-DIR05 (M_FL = M*) : `results/E2_test_summary.json` · `per_run.E2-DIR05-s0.macro_f1` ; M_FL-AT : `results/E4_test_summary.json` · `m_fl_at_clean.macro_f1` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.metrics.macro_f1` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.metrics.macro_f1` ; E2-CENT (moy.) : `results/E2_test_summary.json` · `aggregates.CENT.macro_f1.mean` ; E2-IID (moy.) : `results/E2_test_summary.json` · `aggregates.IID.macro_f1.mean` ; E2-DIR05 (M_FL = M*) (moy.) : `results/E2_test_summary.json` · `aggregates.DIR05.macro_f1.mean`.
- **AUROC macro exacte** — E2-CENT : `results/E1_test_summary.json` · `per_run.E1-DEIT-s0.auroc_macro` ; E2-IID : `results/E2_test_summary.json` · `per_run.E2-IID-s0.auroc_macro` ; E2-DIR05 (M_FL = M*) : `results/E2_test_summary.json` · `per_run.E2-DIR05-s0.auroc_macro` ; M_FL-AT : `results/E4_test_summary.json` · `m_fl_at_clean.auroc_macro` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.metrics.auroc_macro` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.metrics.auroc_macro` ; E2-CENT (moy.) : `results/E2_test_summary.json` · `aggregates.CENT.auroc_macro.mean` ; E2-IID (moy.) : `results/E2_test_summary.json` · `aggregates.IID.auroc_macro.mean` ; E2-DIR05 (M_FL = M*) (moy.) : `results/E2_test_summary.json` · `aggregates.DIR05.auroc_macro.mean`.
- **AUROC macro (approximation par histogramme)** — E2-CENT : `results/E1_test_summary.json` · `per_run.E1-DEIT-s0.auroc_macro_hist` ; E2-IID : `results/E2_test_summary.json` · `per_run.E2-IID-s0.auroc_macro_hist` ; E2-DIR05 (M_FL = M*) : `results/E2_test_summary.json` · `per_run.E2-DIR05-s0.auroc_macro_hist`.

## Décentralisation

*Périmètre :* Entraînement simulé : 89 996 images d'entraînement réparties entre 4 clients simulés sur un seul GPU Colab. Poids : à chaque round, chaque client télécharge le modèle global puis envoie sa mise à jour (2 sens) ; volume = 10 rounds × 4 clients × 2 sens × taille d'un transfert (state_dict float32, 22 104 636 octets). Aucun trafic réseau réel n'est mesuré et aucune garantie de confidentialité n'est démontrée. E2-CENT : équivalent de transfert des images d'entraînement (hypothèse, pas une mesure).

| Indicateur | E2-CENT | E2-IID | E2-DIR05 (M_FL = M*) | M_FL-AT | M* INT8 dynamique | M* FP32 ONNX (comparaison) |
|---|---|---|---|---|---|---|
| Images transférées | 89 996 ˢ | 0 ˢ | 0 ˢ | 0 ˢ | 0 ʰ | 0 ʰ |
| Images transférées · moyenne sur 3 graines | 89 996 ˢ | 0 ˢ | 0 ˢ | — ⁽1⁾ | — ⁽1⁾ | — ⁽1⁾ |
| Poids communiqués | 0 ˢ | 1 768 370 880 octets | 1 768 370 880 octets | 1 768 370 880 octets | 1 768 370 880 octets ʰ | 1 768 370 880 octets ʰ |
| Poids communiqués · moyenne sur 3 graines | 0 ˢ | 1 768 370 880 octets ᶜ | 1 768 370 880 octets ᶜ | — ⁽1⁾ | — ⁽1⁾ | — ⁽1⁾ |

*Sources :*

- **Images transférées** — E2-CENT : `results/phase1_data_summary.json` · `dataset.n_samples.train` (hypothesis: the 4 clients send all their training images to one server) ; E2-IID : `src/federated.py (run_fedavg)` · `` (clients send only model weights; raw images never leave a client) ; E2-DIR05 (M_FL = M*) : `src/federated.py (run_fedavg)` · `` (clients send only model weights; raw images never leave a client) ; M_FL-AT : `src/federated.py (run_fedavg)` · `` (clients send only model weights; raw images never leave a client) ; M* INT8 dynamique : cellule `decentralisation.images_transferred.DIR05.seed_0` ; M* FP32 ONNX (comparaison) : cellule `decentralisation.images_transferred.DIR05.seed_0` ; E2-CENT (moy.) : `results/phase1_data_summary.json` · `dataset.n_samples.train` (hypothesis: the 4 clients send all their training images to one server) ; E2-IID (moy.) : `src/federated.py (run_fedavg)` · `` (clients send only model weights; raw images never leave a client) ; E2-DIR05 (M_FL = M*) (moy.) : `src/federated.py (run_fedavg)` · `` (clients send only model weights; raw images never leave a client).
- **Poids communiqués** — E2-CENT : no model is exchanged in the centralised scenario (definition) ; E2-IID : `results/QR0/inputs/QR0_communication_inputs.json` · `runs.E2-IID-s0.communication_bytes_total` (sum over rounds of 2 x K x model_transfer_bytes) ; E2-DIR05 (M_FL = M*) : `results/QR0/inputs/QR0_communication_inputs.json` · `runs.E2-DIR05-s0.communication_bytes_total` (sum over rounds of 2 x K x model_transfer_bytes) ; M_FL-AT : `results/QR0/inputs/QR0_communication_inputs.json` · `runs.E4-FLAT-DIR05-s0.communication_bytes_total` (sum over rounds of 2 x K x model_transfer_bytes) ; M* INT8 dynamique : cellule `decentralisation.weights_communicated_bytes.DIR05.seed_0` ; M* FP32 ONNX (comparaison) : cellule `decentralisation.weights_communicated_bytes.DIR05.seed_0` ; E2-CENT (moy.) : no model is exchanged in the centralised scenario (definition) ; E2-IID (moy.) : `results/QR0/inputs/QR0_communication_inputs.json` · `runs.E2-IID-s0.communication_bytes_total, runs.E2-IID-s1.communication_bytes_total, runs.E2-IID-s2.communication_bytes_total` (mean over seeds 0-2) ; E2-DIR05 (M_FL = M*) (moy.) : `results/QR0/inputs/QR0_communication_inputs.json` · `runs.E2-DIR05-s0.communication_bytes_total, runs.E2-DIR05-s1.communication_bytes_total, runs.E2-DIR05-s2.communication_bytes_total` (mean over seeds 0-2).

## Fiabilité

*Périmètre :* Test, 7 180 images ; températures ajustées sur la validation. Le seuil τ = 0,9968 n'est appliqué qu'à M* et à ses deux graphes ONNX.

| Indicateur | E2-CENT | E2-IID | E2-DIR05 (M_FL = M*) | M_FL-AT | M* INT8 dynamique | M* FP32 ONNX (comparaison) |
|---|---|---|---|---|---|---|
| ECE après TS | 2,48 % | 2,28 % | 2,06 % | — ⁽3⁾ | 2,18 % | 2,04 % |
| NLL après TS | 0,1783 | 0,1534 | 0,1410 | — ⁽3⁾ | 0,1420 | 0,1411 |
| AURC après TS | 0,00924 | 0,00778 | 0,00548 | — ⁽3⁾ | 0,00528 | 0,00548 |
| Couverture à τ | — ⁽4⁾ | — ⁽4⁾ | 79,35 % | — ⁽4⁾ | 79,35 % | 79,33 % |
| Accuracy sélective à τ | — ⁽4⁾ | — ⁽4⁾ | 99,19 % | — ⁽4⁾ | 99,18 % | 99,19 % |
| Images acceptées à τ | — ⁽4⁾ | — ⁽4⁾ | 5 697 | — ⁽4⁾ | 5 697 | 5 696 |
| Erreurs parmi les acceptées | — ⁽4⁾ | — ⁽4⁾ | 46 ᶜ | — ⁽4⁾ | 47 | 46 |

*Sources :*

- **ECE après TS** — E2-CENT : `results/E3_test_summary.json` · `per_variant.E3-E1-DEIT-s0.T.ece` ; E2-IID : `results/E3_test_summary.json` · `per_variant.E3-E2-IID-s0.T.ece` ; E2-DIR05 (M_FL = M*) : `results/E3_test_summary.json` · `per_variant.E3-E2-DIR05-s0.T.ece` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.metrics.calibration_T_int8.ece` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.metrics.calibration_T_fp32.ece`.
- **NLL après TS** — E2-CENT : `results/E3_test_summary.json` · `per_variant.E3-E1-DEIT-s0.T.nll` ; E2-IID : `results/E3_test_summary.json` · `per_variant.E3-E2-IID-s0.T.nll` ; E2-DIR05 (M_FL = M*) : `results/E3_test_summary.json` · `per_variant.E3-E2-DIR05-s0.T.nll` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.metrics.calibration_T_int8.nll` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.metrics.calibration_T_fp32.nll`.
- **AURC après TS** — E2-CENT : `results/E3_test_summary.json` · `per_variant.E3-E1-DEIT-s0.T.risk_coverage.aurc` ; E2-IID : `results/E3_test_summary.json` · `per_variant.E3-E2-IID-s0.T.risk_coverage.aurc` ; E2-DIR05 (M_FL = M*) : `results/E3_test_summary.json` · `per_variant.E3-E2-DIR05-s0.T.risk_coverage.aurc` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.metrics.calibration_T_int8.risk_coverage.aurc` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.metrics.calibration_T_fp32.risk_coverage.aurc`.
- **Couverture à τ** — E2-DIR05 (M_FL = M*) : `results/E3_test_summary.json` · `per_variant.E3-E2-DIR05-s0.T.selective.coverage` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.selective_T_int8.coverage` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.selective_T_fp32.coverage`.
- **Accuracy sélective à τ** — E2-DIR05 (M_FL = M*) : `results/E3_test_summary.json` · `per_variant.E3-E2-DIR05-s0.T.selective.accuracy_accepted` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.selective_T_int8.accuracy_accepted` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.selective_T_fp32.accuracy_accepted`.
- **Images acceptées à τ** — E2-DIR05 (M_FL = M*) : `results/E3_test_summary.json` · `per_variant.E3-E2-DIR05-s0.T.selective.n_accepted` ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.selective_T_int8.n_accepted` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.selective_T_fp32.n_accepted`.
- **Erreurs parmi les acceptées** — E2-DIR05 (M_FL = M*) : `results/E3_test_summary.json` · `per_variant.E3-E2-DIR05-s0.T.selective.{n_accepted, error_accepted}` (round(n_accepted x error_accepted), integrality checked) ; M* INT8 dynamique : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-dynamic.selective_T_int8.errors_accepted` ; M* FP32 ONNX (comparaison) : `results/E5_test_summary.json` · `per_variant.E5-E2-DIR05-s0-fp32.selective_T_fp32.errors_accepted`.

## Robustesse

*Périmètre :* Test, 7 180 images ; PGD-10, 1 redémarrage, norme L∞, attaque en boîte blanche sur les modèles PyTorch. Non transféré aux graphes ONNX.

| Indicateur | E2-CENT | E2-IID | E2-DIR05 (M_FL = M*) | M_FL-AT | M* INT8 dynamique | M* FP32 ONNX (comparaison) |
|---|---|---|---|---|---|---|
| Accuracy PGD-10, ε = 2/255 | — ⁽5⁾ | — ⁽6⁾ | 2,34 % | 78,48 % | — ⁽7⁾ | — ⁽7⁾ |
| Accuracy PGD-10, ε = 4/255 | — ⁽5⁾ | — ⁽6⁾ | 0,00 % | 64,19 % | — ⁽7⁾ | — ⁽7⁾ |

*Sources :*

- **Accuracy PGD-10, ε = 2/255** — E2-DIR05 (M_FL = M*) : `results/E4_test_summary.json` · `attacks.E4-ATK-E2-DIR05-s0.pgd10x1_eps2.accuracy` ; M_FL-AT : `results/E4_test_summary.json` · `attacks.E4-ATK-E4-FLAT-DIR05-s0.pgd10x1_eps2.accuracy`.
- **Accuracy PGD-10, ε = 4/255** — E2-DIR05 (M_FL = M*) : `results/E4_test_summary.json` · `attacks.E4-ATK-E2-DIR05-s0.pgd10x1_eps4.accuracy` ; M_FL-AT : `results/E4_test_summary.json` · `attacks.E4-ATK-E4-FLAT-DIR05-s0.pgd10x1_eps4.accuracy`.

## Interprétabilité

*Périmètre :* Test de suppression E6 sur 900 images du test ; contrôle par randomisation des poids sur 100 paires (nombre de paires exploitables indiqué). Le Spearman signé et la moyenne des valeurs absolues sont deux statistiques distinctes. Non transféré aux graphes ONNX.

| Indicateur | E2-CENT | E2-IID | E2-DIR05 (M_FL = M*) | M_FL-AT | M* INT8 dynamique | M* FP32 ONNX (comparaison) |
|---|---|---|---|---|---|---|
| Baisse guidée à 25 % | 0,0986 [0,083 ; 0,115] | — ⁽8⁾ | 0,0990 [0,084 ; 0,115] | 0,1886 [0,169 ; 0,209] | — ⁽9⁾ | — ⁽9⁾ |
| Baisse aléatoire à 25 % | 0,2650 [0,241 ; 0,290] | — ⁽8⁾ | 0,2264 [0,204 ; 0,250] | 0,0761 [0,064 ; 0,088] | — ⁽9⁾ | — ⁽9⁾ |
| Différence appariée (guidée − aléatoire) | -0,1663 [-0,192 ; -0,143] | — ⁽8⁾ | -0,1274 [-0,152 ; -0,102] | 0,1126 [0,094 ; 0,132] | — ⁽9⁾ | — ⁽9⁾ |
| Spearman signé (contrôle par randomisation) | -0,0047 [-0,039 ; 0,028] (n = 100/100) | — ⁽8⁾ | 0,0837 [0,050 ; 0,116] (n = 100/100) | -0,0987 [-0,142 ; -0,061] (n = 100/100) | — ⁽9⁾ | — ⁽9⁾ |
| Moyenne des valeurs absolues de Spearman | 0,1389 [0,120 ; 0,158] (n = 100/100) | — ⁽8⁾ | 0,1518 [0,129 ; 0,176] (n = 100/100) | 0,1812 [0,154 ; 0,209] (n = 100/100) | — ⁽9⁾ | — ⁽9⁾ |

*Sources :*

- **Baisse guidée à 25 %** — E2-CENT : `results/E6/E6-E1-DEIT-s0/result.json` · `deletion.25.guided_drop.mean` ; E2-DIR05 (M_FL = M*) : `results/E6/E6-E2-DIR05-s0/result.json` · `deletion.25.guided_drop.mean` ; M_FL-AT : `results/E6/E6-E4-FLAT-DIR05-s0/result.json` · `deletion.25.guided_drop.mean`.
- **Baisse aléatoire à 25 %** — E2-CENT : `results/E6/E6-E1-DEIT-s0/result.json` · `deletion.25.random_drop.mean` ; E2-DIR05 (M_FL = M*) : `results/E6/E6-E2-DIR05-s0/result.json` · `deletion.25.random_drop.mean` ; M_FL-AT : `results/E6/E6-E4-FLAT-DIR05-s0/result.json` · `deletion.25.random_drop.mean`.
- **Différence appariée (guidée − aléatoire)** — E2-CENT : `results/E6/E6-E1-DEIT-s0/result.json` · `deletion.25.paired_guided_minus_random.mean` ; E2-DIR05 (M_FL = M*) : `results/E6/E6-E2-DIR05-s0/result.json` · `deletion.25.paired_guided_minus_random.mean` ; M_FL-AT : `results/E6/E6-E4-FLAT-DIR05-s0/result.json` · `deletion.25.paired_guided_minus_random.mean`.
- **Spearman signé (contrôle par randomisation)** — E2-CENT : `results/E6/E6-E1-DEIT-s0/result.json` · `sanity.spearman_native.mean` ; E2-DIR05 (M_FL = M*) : `results/E6/E6-E2-DIR05-s0/result.json` · `sanity.spearman_native.mean` ; M_FL-AT : `results/E6/E6-E4-FLAT-DIR05-s0/result.json` · `sanity.spearman_native.mean`.
- **Moyenne des valeurs absolues de Spearman** — E2-CENT : `results/E6/E6-E1-DEIT-s0/result.json` · `sanity.abs_spearman_native.mean` ; E2-DIR05 (M_FL = M*) : `results/E6/E6-E2-DIR05-s0/result.json` · `sanity.abs_spearman_native.mean` ; M_FL-AT : `results/E6/E6-E4-FLAT-DIR05-s0/result.json` · `sanity.abs_spearman_native.mean`.

## Efficacité

*Périmètre :* Taille : octets du fichier ONNX (1 Mo = 10⁶ octets). Latence : médiane du temps d'inférence ONNX seul (session.run), lot 1, sur 50 images de validation, 50 préchauffages et 500 mesures, threads automatiques. La session locale 2 est la référence descriptive, désignée après les mesures ; la session 1 sert d'analyse de sensibilité et Colab CPU est rapporté séparément (JSON). 5,23 ms est donc une médiane d'inférence, sans prétraitement, interface ni explication. Aucune conclusion causale sur VNNI.

| Indicateur | E2-CENT | E2-IID | E2-DIR05 (M_FL = M*) | M_FL-AT | M* INT8 dynamique | M* FP32 ONNX (comparaison) |
|---|---|---|---|---|---|---|
| Taille du fichier ONNX | 22,25 Mo ᶜ | — ⁽10⁾ | 22,25 Mo ᶜ | — ⁽10⁾ | 6,38 Mo ᶜ | 22,25 Mo ᶜ |
| Latence médiane, PC local, session 2 | 6,73 ms | — ⁽10⁾ | 7,00 ms | — ⁽10⁾ | 5,23 ms | 7,00 ms |

*Sources :*

- **Taille du fichier ONNX** — E2-CENT : `results/freeze.json` · `E5-E1-DEIT-s0-fp32.graph.bytes` (bytes / 10^6) ; E2-DIR05 (M_FL = M*) : `results/freeze.json` · `E5-E2-DIR05-s0-fp32.graph.bytes` (bytes / 10^6) ; M* INT8 dynamique : `results/freeze.json` · `E5-E2-DIR05-s0-dynamic.graph.bytes` (bytes / 10^6) ; M* FP32 ONNX (comparaison) : `results/freeze.json` · `E5-E2-DIR05-s0-fp32.graph.bytes` (bytes / 10^6).
- **Latence médiane, PC local, session 2** — E2-CENT : `results/E5_benchmark/local-pc_session2/E5_latency_local-pc.json` · `latency.E5-E1-DEIT-s0-fp32.0.p50_ms` ; E2-DIR05 (M_FL = M*) : `results/E5_benchmark/local-pc_session2/E5_latency_local-pc.json` · `latency.E5-E2-DIR05-s0-fp32.0.p50_ms` ; M* INT8 dynamique : `results/E5_benchmark/local-pc_session2/E5_latency_local-pc.json` · `latency.E5-E2-DIR05-s0-dynamic.0.p50_ms` ; M* FP32 ONNX (comparaison) : `results/E5_benchmark/local-pc_session2/E5_latency_local-pc.json` · `latency.E5-E2-DIR05-s0-fp32.0.p50_ms`.

## Motifs des cellules indisponibles

1. une seule graine (graine 0) : aucune moyenne sur trois graines n'existe pour cette variante
2. approximation par histogramme non enregistrée pour cette évaluation (seule l'AUROC exacte existe)
3. logits de test propres de M_FL-AT non sauvegardés lors de l'interruption d'E4_TEST (06/12/2026), non réévalués (E3_test_summary.json : unavailable) ; non reconstruits depuis E6
4. sans objet : le seuil τ a été gelé pour M* seulement (E3) et n'est pas propagé à cette variante
5. E4 n'a attaqué E1-DEIT-s0 qu'avec FGSM ; aucune mesure PGD-10
6. non attaqué dans E4
7. non mesuré sur les graphes ONNX ; les résultats E4 portent sur les modèles PyTorch seulement (non transférés)
8. non expliqué dans E6
9. non mesuré sur les graphes ONNX ; les résultats E6 portent sur les modèles PyTorch seulement (non transférés)
10. aucun export ONNX (E5 couvre M*, E1-R18-s0 et E1-DEIT-s0)

Les moyennes sur 3 graines absentes des tableaux (lignes omises quand aucune variante n'en a) ont les motifs suivants : une seule graine évaluée pour E3, E4, E5 et E6 ; M_FL-AT et les graphes ONNX n'ont qu'une graine.

## Précision de calcul

- `pytorch_test_eval` — PyTorch, DeiT-Tiny (timm), poids float32. Établi : dans src/evaluate.py aux commits du journal de test (152b464 pour E1, cf59bf1 pour E2, 4180f96 pour le test propre de M_FL-AT), evaluate_test appelle predict sans modifier amp=True, et predict exécute la passe avant sous torch.autocast('cuda', float16) lorsque le périphérique est CUDA ; les logits sont convertis en float32 avant d'être sauvegardés. Non établi : le périphérique des évaluations de test n'est pas enregistré dans E1/E2/E4_test_summary.json (les notebooks choisissent CUDA lorsqu'il est disponible) : l'autocast float16 est le chemin du code sur GPU, pas un fait enregistré.
- `e3_archived_logits` — NumPy, à partir des logits de test archivés d'E1/E2 (float32). Établi : E3 recalcule calibration, courbe risque-couverture et métriques sélectives à partir des seuls logits archivés (E3_test_summary.json : source) ; aucun modèle n'est exécuté sur le test ; probabilités en float64. Hérite de : pytorch_test_eval (pour les logits eux-mêmes).
- `e4_attacks` — PyTorch, poids float32. Établi : dans src/robustness.py au commit fef8ecc, fgsm et pgd utilisent amp=False par défaut et evaluate_attacks évalue model(x_adv) sans autocast. Non établi : le périphérique et les réglages TF32 ne sont pas enregistrés dans E4_test_summary.json.
- `e6_strict_fp32` — PyTorch, FP32 strict sur CUDA. Établi : environnement de E6_test_summary.json : précision fp32, Tesla T4, TF32 désactivé, algorithmes déterministes (E6-amendment-1).
- `e5_onnx` — ONNX Runtime CPU. Établi : E5_test_summary.json : plateforme colab-cpu avec verrou CPU vérifié, lot 1 ; graphe FP32 ou graphe INT8 dynamique (MatMulInteger) ; les 24 changements de classe et 139 changements de statut comparent uniquement ces deux graphes.
- `onnx_file` — fichier ONNX. Établi : taille en octets inscrite dans results/freeze.json (graph.bytes).
- `e5_benchmark` — ONNX Runtime CPU, lot 1. Établi : src/edge.latency : seul session.run est chronométré (perf_counter_ns), les entrées étant préparées avant la mesure.
- `fedavg_counters` — FedAvg simulé (src/federated.py). Établi : communication_bytes = 2 × K × model_transfer_bytes par round, model_transfer_bytes = taille du state_dict float32 (src/federated.state_bytes) ; 4 clients simulés séquentiellement sur un seul GPU Colab ; ni réseau, ni surcoût de protocole, ni compression.
- `scenario` — définition du scénario. Établi : conséquence de la conception, pas une mesure.

Conséquence : les colonnes E2-CENT, E2-IID, E2-DIR05 et M_FL-AT ne sont pas étiquetées « PyTorch FP32 ». L'écart d'une acceptation entre E3 (logits PyTorch archivés) et E5 ONNX FP32 n'est attribué à aucune cause unique.

## Stabilité individuelle des décisions (E5, graphes ONNX FP32 et INT8 dynamique de M*)

- Changements de classe : **24** sur 7 180 images.
- Changements de statut au seuil τ : **139** (69 acceptées → revue, 70 revue → acceptées) ; solde des acceptations +1 ; 0 image cumule les deux changements.
- La couverture globale varie de +1 image alors que la décision de revue change pour 1,94 % des images.
- Source : `results/QR0/inputs/QR0_E5_decision_stability.json`, dérivé des logits de test archivés d'E5 (membre `logits` seulement, sans étiquette ni image). Le sens des changements de classe (correct → incorrect) demande les étiquettes du test et n'est pas recalculé.

## Contrôles

| Source | Images | Acceptées | Erreurs parmi les acceptées |
|---|---:|---:|---:|
| E3 · logits PyTorch archivés de M* | 7 180 | 5 697 | 46 |
| E5 · M* ONNX FP32 | 7 180 | 5 696 | 46 |
| E5 · M* ONNX INT8 dynamique | 7 180 | 5 697 | 47 |

La comparaison de quantification porte sur les deux lignes E5. La ligne E3 provient des logits PyTorch archivés (voir « Précision de calcul »).

- Changements de classe déduits de l'accord archivé d'E5 : 24.
- Mêmes images de banc dans les trois sessions : oui.

## Dictionnaire des sources

| Fichier | SHA-256 des octets lus |
|---|---|
| `results/E1_test_summary.json` | `1d68c2c24ce4d9f20130262d33cfc3d91d9e5482e16fdf1fbf132a6676d76c99` |
| `results/E2_test_summary.json` | `7379f9c01b211ba959a6339ef890102add47df361e54268296aa30bd4340510d` |
| `results/E3_test_summary.json` | `dcd78a7aef5eec30d3d2646ab72151a782613fa3e419c577632c66c63f942f46` |
| `results/E4_test_summary.json` | `2027b1ae694affb85acaa43e0341c863c85ac25146ea2b2a92fa179a887c9c27` |
| `results/E5_benchmark/colab-cpu/E5_latency_colab-cpu.json` | `4fcf91aaa1d31e8ccdc976693f35e2594d404e114b5ce6a3545733d4cccf4d38` |
| `results/E5_benchmark/local-pc_session1/E5_latency_local-pc.json` | `0ada03bf0cea4dc00f7ad8325b5e3d1d29b0b923628d0a372879b9beddb23eaa` |
| `results/E5_benchmark/local-pc_session2/E5_latency_local-pc.json` | `032d38d87a71f6c99a4513191b4b240f8a5ff2f40d9fb0df3e9a3a9959b2a9f6` |
| `results/E5_test/E5-E2-DIR05-s0-dynamic/manifest.json` | `8ea9bb6d917f38df930603c7ff472ac38b89fced324eb11b63c5208f269eaad2` |
| `results/E5_test/E5-E2-DIR05-s0-fp32/manifest.json` | `19d5bbc229945bcd6586b598a069bb5aa980dac54458837764087fa83ba62d0d` |
| `results/E5_test_summary.json` | `f47bbe8a095456cd34fa5fa12df88d5c9c583e8c27bb19b67395d864d3a74b64` |
| `results/E6/E6-E1-DEIT-s0/result.json` | `272e2195e619086141e219813a189abf4a50abcb54bf415c2c24781656c1bdf0` |
| `results/E6/E6-E2-DIR05-s0/result.json` | `00f381ce5afc4b960693024514573150bd0f8aceb5b779b9a399ae680db7bace` |
| `results/E6/E6-E4-FLAT-DIR05-s0/result.json` | `16a3cf12d40eb84577f3ed2d43572b4d987bd9112f3c0ce1a2de787b9a8a2ce0` |
| `results/QR0/inputs/QR0_E5_decision_stability.json` | `8b9da2fcb00bd41a87a007578d652932123eb8b97b65d701b2037bd73b1572f8` |
| `results/QR0/inputs/QR0_communication_inputs.json` | `bc5a6f0548b8620b16cb55bcd7a81bc78a1ffb688b2f750fc1c4d5ba5a666bf0` |
| `results/QR0/inputs/QR0_histories_provenance.json` | `64e45e074a981f2b7bd271cc0e23144dfb0ed6f910fb61b067eb89c0733489b1` |
| `results/freeze.json` | `8ff7b6d680f51662982cfda8047d2277ab12c237323ee87fedbbf13968309596` |
| `results/phase1_data_summary.json` | `54201b734ab996b9c235efc4ce0ed9f5d62db0f7827c0351d056ebbfe5f71784` |
