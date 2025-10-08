# Setup Instructions

## 1. Installation des dépendances

### Avec uv (recommandé)
```bash
cd tinyrec-lab
uv add torch pyyaml numpy tqdm datasets
```

### Avec pip
```bash
cd tinyrec-lab
pip install -r requirements.txt
```

## 2. Authentification Hugging Face

Le dataset [sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme) nécessite une authentification Hugging Face.

### Créer un compte Hugging Face
1. Aller sur [https://huggingface.co/join](https://huggingface.co/join)
2. Créer un compte gratuit

### Obtenir un token d'accès
1. Aller dans Settings > Access Tokens
2. Créer un nouveau token (Read access suffit)
3. Copier le token

### Se connecter avec le CLI
```bash
uv run huggingface-cli login
# ou avec pip
huggingface-cli login
```

Coller le token quand demandé.

## 3. Vérifier l'installation

```bash
uv run python test_dataset.py
```

Si le test échoue, vérifier que vous êtes bien authentifié avec Hugging Face (étape 2).

## 4. Lancer un entraînement test

```bash
uv run python train.py --config configs/test.yaml
```

Ceci entraîne sur 1000 samples pendant 2 epochs pour tester rapidement.

## 5. Entraînement complet

```bash
uv run python train.py --config configs/default.yaml
```

Utilise le dataset complet (3.83M samples) pour 50 epochs.

