# QR0 · tableau scientifique (étape 7.3)

Tableau de synthèse demandé par le protocole (`docs/PROTOCOLE_EXPERIMENTAL.md`, §6) : cinq variantes (E2-CENT, E2-IID,
E2-DIR05 = M_FL = M*, M_FL-AT, M* INT8 dynamique) et une colonne de comparaison M* FP32 ONNX, sur six dimensions.

| Fichier | Contenu |
|---|---|
| `QR0_table.json` | 258 cellules en précision complète : statut, valeur (null si indisponible), unité, source (fichier et champ, ou formule), modèle, moteur, provenance du calcul, périmètre des données et effectif |
| `QR0_table.md` | Lecture en français, valeurs arrondies, motifs d'indisponibilité, sources par indicateur, précision de calcul, contrôles, empreintes des sources |
| `inputs/QR0_communication_inputs.json` | Extrait minimal de 7 résumés de runs vérifiés (E2-IID et E2-DIR05, graines 0 à 2, M_FL-AT) : configuration, nombre de rounds, taille d'un transfert, compteurs de communication par round. Aucun chemin, aucun champ d'environnement, aucun historique d'entraînement |
| `inputs/QR0_histories_provenance.json` | Correspondance entre l'extrait et les fichiers originaux hors Git (SHA-256 et statut de vérification) |
| `inputs/QR0_E5_decision_stability.json` | Comptes agrégés de stabilité des décisions entre les deux graphes ONNX de M* (D7-11), dérivés des logits de test archivés |

## Reconstruction

Depuis un clone propre, sans modèle, sans jeu de données et sans fichier NPZ :

```
python scripts/build_qr0.py                      # mode publish : s'arrête avant écriture si une entrée ou un contrôle échoue
python -m pytest -q tests/qr0                    # contrôles publics
```

Les sorties sont en UTF-8 avec fins de ligne LF, sans horodatage ; deux générations donnent les mêmes octets. Une copie de
travail dont un fichier JSON a été converti en CRLF est refusée (aucune normalisation silencieuse d'empreinte).

Les deux fichiers dérivés de `inputs/` se régénèrent seulement avec les artefacts privés (logits de test archivés d'E5,
résumés de runs vérifiés) : `scripts/qr0_derived.py`, `scripts/verify_histories.py` puis `scripts/qr0_extract_histories.py`.
Le contrôle facultatif correspondant est `MEDITRUST_QR0_PRIVATE=1 python -m pytest -q tests/qr0`. Aucune image ni étiquette
du test n'est lue.
