# Procédure de vérification manuelle CR9 (étape 7.2)

**Critère CR9** (cahier des charges, §14) : application lancée localement, prédisant avec les modèles réels, affichant confiance calibrée, revue experte, explication et latence. Preuve attendue : capture et procédure de lancement.

## Statut de CR9 (mis à jour le 21/12/2026)

**Vérification manuelle partielle ; CR9 n'est pas clos.**

| Élément | Statut |
|---|---|
| Lancement local par Anasse | observé |
| Étape A (#7384, accepté et correct) | observée par Anasse |
| Étapes B à L | non exécutées manuellement ; couvertes à des degrés divers par les contrôles techniques (tests `tests/application`, parcours Playwright de l'étape 7.2 avec requêtes externes bloquées, `scripts/cr9_expected.py`) |
| Exécution manuelle complète du parcours | à faire, au moment choisi par Anasse |
| Contrôles automatiques de la finalisation (21/12/2026) | 191 tests applicatifs et QR0 ; parcours Playwright des cinq espaces (tous les onglets de Trust & robustness et de Federated learning) à 1440, 1366, 1920 et 390 px : aucun débordement horizontal, aucune requête hors `127.0.0.1`, aucune erreur JavaScript ; captures dans `runs/app_review/final/` (hors Git) |

Les espaces Federated learning, Trust & robustness et Edge AI n'affichent que des résultats archivés ; ils ne font pas partie du critère CR9, qui porte sur la prédiction. Leur relecture visuelle par Anasse reste à faire avec le parcours manuel.

Les contrôles techniques ne remplacent pas la vérification manuelle : ils montrent que l'interface affiche les valeurs calculées par le code, pas qu'un utilisateur a parcouru et accepté chaque écran.

**Règle D7-9 (19/12/2026)** : la vérification porte exclusivement sur des images de **validation**. Aucune image ni étiquette de test n'est utilisée.

Les valeurs attendues ci-dessous ont été calculées par `scripts/cr9_expected.py` avec le code de l'application sur le PC local (sortie : `runs/app_review/7.2/cr9_expected.json`). Les confiances INT8 peuvent différer très légèrement sur un autre processeur (voir `runs/app_review/7.2/int8_platform_diagnostic.md`) ; les classes et les statuts doivent être identiques.

## 0. Préparation

```powershell
cd <dossier du dépôt MediTrust>
.\.venv-app\Scripts\python.exe scripts\verify_artifacts.py      # attendu : 4 [ok] + examples ok, code 0
.\.venv-app\Scripts\python.exe -m app --inbrowser               # http://127.0.0.1:7860
```

Attendu dans la console : `ready artifacts_ok=4 artifacts=4 examples=18`, puis l'adresse `http://127.0.0.1:7860`.

Repère : la position *p* d'un exemple correspond à la miniature *p + 1* de la bande « Validation samples » (le compteur affiche « *p + 1* of 18 »). On peut aussi ouvrir directement `http://127.0.0.1:7860/analysis?sample=p`.

## 1. Parcours

| Étape | Exemple | Mode | Attendu à l'écran |
|---|---|---|---|
| A. Accepté et correct | miniature 4, validation #7384, Lymphocytes | INT8 dynamic | Lymphocytes · **99.979%** · pastille verte **Accepted** · top-3 : Lymphocytes 99.979%, Smooth muscle 0.005%, Normal colon mucosa 0.004% · « FP32 and INT8 agree on class and status » |
| B. Revue experte, classe correcte | miniature 13, #453, Normal colon mucosa | INT8 dynamic | Normal colon mucosa · **99.496%** · pastille ambre **Expert review required** · première ligne du top-3 = 99.496% (même chaîne que la confiance) · seuil 99.680% |
| C. Revue experte, erreur du modèle | miniature 15, #9372, étiquette Colorectal adenocarcinoma epithelium | INT8 dynamic | Adipose tissue · **47.169%** · **Expert review required** · « Reference label » : Colorectal adenocarcinoma epithelium |
| D. Proche du seuil, statuts différents | miniature 11, #5359, Colorectal adenocarcinoma epithelium | Compare | Classe identique, pastille **Review status differs** · INT8 99.690% **Accepted** · FP32 99.653% **Expert review required** · bannière ambre « Review status differs between INT8 and FP32 » |
| E. Désaccord de classe | miniature 16, #235, Normal colon mucosa | Compare | Titre **Model disagreement** · pastille **Classes differ** · deux colonnes de même poids : INT8 Normal colon mucosa 51.914% / FP32 Colorectal adenocarcinoma epithelium 49.342%, chacune **Expert review required** · aucune confiance globale · bannière informative |
| F. Carte d'attention | miniature 17, #4228, Debris | INT8 dynamic, puis **View attention** | Premier calcul : « Computing attention… The first map loads the PyTorch model » (quelques secondes), puis la carte ; texte « From the PyTorch FP32 reference model, not from the INT8 model. Not class-specific. » ; note ambre « **The models predict different classes.** PyTorch FP32: Debris · ONNX FP32: Debris · ONNX INT8 dynamic: Lymphocytes. Attention rollout comes from the PyTorch FP32 model and is not class-specific. » ; curseur Overlay actif ; l'icône ⓘ ouvre « About attention maps » (provenance FP32, non spécifique à la classe, attention ≠ attribution causale, pas de validation médicale, H6a **not supported** pour M*) |
| G. Comparaison FP32/INT8 | miniature 4 (#7384) | Compare | Titre Lymphocytes · deux colonnes : INT8 99.979% / FP32 99.978%, toutes deux **Accepted** · pas de bannière |
| H. Import d'image | fichier `runs\app_cache\examples\03_val07384.png` (image de validation #7384), bouton **Upload image** du viewer | INT8 dynamic | Encadré permanent « **User-provided image** … may be unreliable, even at high confidence » · « No heuristic warning » · Lymphocytes **99.979%** Accepted, identique à l'étape A · « Reference label : None » |
| I. Erreurs d'import | un fichier GIF ou un fichier non image | – | Message rouge lisible (« Unsupported format GIF… » / « The file is not a readable image. ») ; l'exemple précédent reste affiché |
| J. Latence | carte DeiT-Tiny, étapes A et F | INT8 dynamic | « Median CPU inference » **5.23 ms** (benchmark officiel E5, ONNX seul, lot 1) ; ⓘ ouvre « Latency values » ; « This prediction » : quelques ms (session.run mesuré maintenant) ; « This explanation » : « not requested » en vue Original, durée en ms en vue Attention |
| K. Confidentialité | en-tête et Data sources | – | « Local · Offline », « Not for clinical use » permanent ; voir §2 |
| L. Sources | **Data sources** (barre latérale) | – | Tableau : chaque valeur affichée avec son fichier `results/…` et son champ ; en Overview, le survol d'une carte affiche sa source |

## 2. Contrôles de confidentialité

1. L'adresse est `127.0.0.1` ; aucun lien public n'est affiché dans la console (`share=False`).
2. Après l'étape H, le dossier temporaire Gradio reste vide :
   ```powershell
   (Get-ChildItem $env:TEMP\meditrust_gradio -Recurse -File | Measure-Object).Count    # attendu : 0
   ```
3. Dans les outils de développement du navigateur (F12 → Application) : `localStorage` vide ; `sessionStorage` ne contient que `meditrust.view` (variante, mode Compare, position de l'exemple), jamais l'image importée.
4. Le journal de la console ne contient ni nom de fichier ni contenu d'image (lignes du type `analyze_upload ok=True ms=…`).
5. Fermer l'onglet puis rouvrir l'application : l'image importée n'est plus disponible.

## 3. Captures à conserver pour CR9

Les captures de référence de cette étape sont dans `runs/app_review/7.2/`. Pour la validation, une capture personnelle des étapes A, B, E, F et H suffit.

## 4. Hors périmètre

- Aucune image de test, aucun nouvel entraînement, aucune nouvelle évaluation scientifique.
- Les contrôles d'entrée sont des heuristiques : ils ne constituent pas un détecteur hors distribution (une image de bruit est classée Background à 92.469%).
