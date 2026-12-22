# CNN entraîné de zéro vs transfert d'apprentissage — Animals-10

Master IA · Cohorte de mars · Partie 7 / Devoir.

## Objectif

Classer les images d'[Animals-10](https://www.kaggle.com/datasets/alessiocorrado99/animals10)
en **10 classes** et comparer un **CNN entraîné de zéro** (famille A) et un **ResNet-18 préentraîné
sur ImageNet** en transfert d'apprentissage (famille B), chacun avec **deux optimiseurs** (SGD avec
momentum, AdamW) : convergence, performances par classe, coût d'entraînement.

**Résultat principal :** sur le test, ResNet-18 atteint un F1 macro de **0,972**, contre **0,767** pour le
CNN entraîné de zéro.

## Environnement

| Élément | Version |
|---|---|
| OS | Windows 11 |
| Python | 3.12.16 |
| PyTorch / Torchvision | 2.8.0+cu128 / 0.23.0+cu128 |
| GPU | NVIDIA GeForce RTX 4060 Laptop (8 Go) |
| Autres | voir `requirements.txt` |

```bash
python -m venv .venv            # chemin court conseillé sous Windows (DLL CUDA)
.venv\Scripts\activate
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

## Données

- Source : Kaggle `alessiocorrado99/animals10`, **version 2**, téléchargée le **15/12/2026**.
- 26 179 images JPEG/PNG de tailles variées, un dossier par classe (noms italiens) dans `raw-img/`.
- Téléchargement : soit manuellement (placer `raw-img` dans `data/animals10/`), soit automatiquement
  par la cellule « Option B » du notebook (`kagglehub.dataset_download('alessiocorrado99/animals10/versions/2')`).
- Les données, poids préentraînés et checkpoints **ne sont pas versionnés** (`.gitignore`).

| Dossier | Classe | Dossier | Classe |
|---|---|---|---|
| cane | Chien | gatto | Chat |
| cavallo | Cheval | mucca | Vache |
| elefante | Éléphant | pecora | Mouton |
| farfalla | Papillon | ragno | Araignée |
| gallina | Poule | scoiattolo | Écureuil |

**Qualité / exclusions** : audit complet (lisibilité, tailles, modes, MD5). Aucun fichier illisible et
aucun doublon exact : aucune image n'est exclue (`artifacts/excluded.csv` est vide). 51 images non RGB
sont converties en RGB au chargement. Les quasi-doublons ne sont pas détectés par MD5. Certaines étiquettes
sont fausses (voir « Analyse ») ; elles ont été découvertes après le test et laissées telles quelles.

## Protocole

- Graine `SEED = 42` (Python, NumPy, PyTorch, générateurs des DataLoader). `cudnn.benchmark = True` : les
  résultats peuvent varier légèrement d'une exécution à l'autre.
- Split **stratifié 70/15/15** sur les 26 179 images, figé dans `artifacts/split.csv` ;
  `artifacts/class_to_idx.json` donne la correspondance dossier → indice.
- Train : `RandomResizedCrop(224, scale=(0.8, 1))`, `RandomHorizontalFlip`, `ColorJitter(0.2, 0.2, 0.2)`,
  normalisation ImageNet. Val/test : `Resize(256)`, `CenterCrop(224)`, normalisation ImageNet.
- Budget commun : 224 px, lots de 32, **12 époques au maximum**, arrêt anticipé (patience 4) sur le F1 macro
  de validation, weight decay 1e-4, scheduler cosinus, `CrossEntropyLoss`, AMP float16.
- Recherche du learning rate : 3 valeurs par (famille, optimiseur) sur un sous-ensemble fixe
  (3 000 images train / 1 000 val, 3 époques), choix au F1 macro de validation (`results/lr_search.csv`).
- Le **test** n'est utilisé qu'une fois, pour les deux modèles sélectionnés.

### Modèles

- **A — `AnimalCNN`** : 5 blocs `[Conv3×3-BN-ReLU]×2 → MaxPool → Dropout2d`, largeurs 32→384, GAP,
  Dropout(0,4), Linear(384, 10). Initialisation Kaiming. ≈ 3,4 M paramètres, tous entraînables.
- **B — ResNet-18** `ResNet18_Weights.IMAGENET1K_V1` : `conv1`→`layer3` gelés (BN gelées maintenues en
  mode `eval`), `layer4` + nouvelle tête `Dropout(0,3) → Linear(512, 10)` entraînés.

| Expérience | Famille | Optimiseur |
|---|---|---|
| A1 | CNN de zéro | SGD (momentum 0,9, Nesterov) |
| A2 | CNN de zéro | AdamW |
| B1 | ResNet-18 transfert | SGD (momentum 0,9, Nesterov) |
| B2 | ResNet-18 transfert | AdamW |

## Lancer les expériences

Tout est dans `notebook.ipynb` : *Restart & Run All* (cellules de haut en bas).

- Paramètres (section **D0**) : `MAX_EPOCHS`, `PATIENCE`, `NUM_WORKERS`, `FORCE_RETRAIN`, `FORCE_LR_SEARCH`.
- Valeurs utilisées pour les résultats ci-dessous : `MAX_EPOCHS = 12`, `PATIENCE = 4`, `NUM_WORKERS = 6`.
- `FORCE_RETRAIN = True` relance les quatre entraînements même si des checkpoints existent. Sur un dépôt
  fraîchement cloné, les checkpoints sont absents : l'entraînement démarre automatiquement.
- Pour une seule expérience, ne garder que sa ligne dans la liste `EXPERIMENTS` (section **D4**). Le test
  final (D6) a besoin d'au moins une expérience par famille.
- Les checkpoints sont écrits dans `checkpoints/<exp>.pt` (meilleur F1 macro val) ; s'ils existent avec
  leur historique `results/history_<exp>.csv`, ils sont rechargés au lieu d'être réentraînés.
- Ligne de commande : `jupyter nbconvert --to notebook --execute --inplace notebook.ipynb`.

## Sélection, rechargement et évaluation

Le meilleur checkpoint de chaque entraînement est choisi au **F1 macro de validation**, puis on retient
la meilleure expérience de chaque famille. La section **D6** recharge ces deux checkpoints
(`torch.load` → `build_model(ckpt['config'])` → `load_state_dict`) et les évalue sur les mêmes images
de test. Chaque checkpoint contient : `state_dict`, configuration, époque, score val, `class_to_idx`,
prétraitement.

## Résultats

### Les quatre expériences

| Exp. | Modèle | LR initial | Param. entraînables | Meilleure époque | F1 macro val | Accuracy val | Durée mesurée | Époque médiane |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A1 | CNN de zéro, SGD | 0,01 | 3,39 M | 11 / 12 | 0,7278 | 0,7471 | 16,6 min | 52 s |
| **A2** | CNN de zéro, AdamW | 3e-4 | 3,39 M | 11 / 12 | 0,7563 | 0,7777 | 54,9 min | 52 s |
| B1 | ResNet-18, SGD | 0,003 | 8,40 M | 12 / 12 | 0,9744 | 0,9766 | 6,3 min | 27 s |
| **B2** | ResNet-18, AdamW | 1e-4 | 8,40 M | 10 / 12 | 0,9748 | 0,9763 | 5,8 min | 24 s |

En gras : configuration retenue dans chaque famille. La durée totale de A2 n'est pas représentative (une époque
a pris 41 min pour une raison non mesurée) ; comparer plutôt les durées médianes par époque.

![Courbes d'apprentissage](results/learning_curves.png)

### Test final (3 927 images, deux modèles retenus)

| Modèle | Partition | Loss | Accuracy | Précision macro | Rappel macro | F1 macro |
|---|---|---:|---:|---:|---:|---:|
| A2 | validation | 0,6590 | 0,7777 | 0,7830 | 0,7390 | 0,7563 |
| A2 | **test** | 0,6347 | 0,7904 | 0,7888 | 0,7546 | 0,7674 |
| B2 | validation | 0,1090 | 0,9763 | 0,9776 | 0,9721 | 0,9748 |
| B2 | **test** | 0,1071 | 0,9743 | 0,9730 | 0,9709 | 0,9719 |

| Classe | F1 A2 | F1 B2 | Effectif test |
|---|---:|---:|---:|
| Chien | 0,783 | 0,975 | 730 |
| Cheval | 0,752 | 0,972 | 393 |
| Éléphant | 0,758 | 0,975 | 217 |
| Papillon | 0,812 | 0,979 | 317 |
| Poule | 0,882 | 0,980 | 465 |
| Chat | 0,672 | 0,980 | 250 |
| Vache | 0,673 | 0,942 | 280 |
| Mouton | 0,716 | 0,946 | 273 |
| Araignée | 0,890 | 0,987 | 723 |
| Écureuil | 0,736 | 0,984 | 279 |

![Matrices de confusion](results/confusion_matrices_test.png)

## Analyse

- **Convergence** : ResNet-18 dépasse 0,95 de F1 de validation dès la première époque avec AdamW (0,950 avec
  SGD). Le CNN de zéro part de 0,27 à 0,37 et progresse jusqu'à l'époque 11.
- **Surapprentissage** : modéré pour B2 (F1 de 0,999 sur le train, 0,975 en validation), sans dégradation de la
  validation. Aucun signe net pour le CNN, qui semble plutôt sous-entraîné.
- **Optimiseur** : AdamW dépasse SGD de 0,028 pour le CNN. Pour ResNet-18, l'écart de 0,0004 est négligeable.
- **Classes difficiles** : Chat, Vache et Mouton pour A2 ; Vache et Mouton pour B2.
- **Coût** : environ 24 s par époque pour B2 contre 52 s pour A2, sans compter le préentraînement ImageNet.
- **Étiquettes fausses** : parmi les dix erreurs les plus confiantes de B2, six viennent d'une étiquette
  incorrecte (par exemple des poules rangées dans `mucca`). Le test n'a pas été modifié après coup.

L'analyse complète et les erreurs commentées sont dans les sections **D7** et **D8** du notebook.

## Limites et pistes d'amélioration

- Une seule graine : répéter avec 3 à 5 graines pour mesurer la variabilité.
- Les quatre learning rates retenus sont les plus petits testés : étendre la grille vers le bas.
- CNN de zéro encore en progression : l'entraîner plus longtemps (30 à 50 époques).
- Étiquettes fausses en nombre inconnu et quasi-doublons non détectés : nettoyer le corpus avant le split.
- Comparer la tête seule, `layer4` et le fine-tuning complet de ResNet-18.

## Fichiers produits

- `artifacts/` : `split.csv`, `class_to_idx.json`, `excluded.csv`
- `results/` : `lr_search.csv`, `history_*.csv`, `experiments_summary.csv`,
  `final_val_test_metrics.csv`, `test_per_class.csv`, `test_errors.csv`, figures PNG.

## Vidéo

Lien vers la vidéo de présentation : *à ajouter*.
