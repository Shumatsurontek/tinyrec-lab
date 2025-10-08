# Guide d'utilisation

## Installation

### Avec uv (recommandé)
```bash
uv add torch pyyaml numpy tqdm datasets
```

### Avec pip
```bash
pip install -r requirements.txt
```

### Authentification Hugging Face

Le dataset Sudoku Extreme peut nécessiter une authentification:
```bash
uv run huggingface-cli login
# ou avec pip
huggingface-cli login
```

## Préparation des données

1. Crée tes datasets dans `data/` selon le format décrit dans `data/README.md`
2. Ajuste les chemins dans `configs/default.yaml`

## Entraînement

### Avec uv
```bash
uv run python train.py --config configs/default.yaml
```

### Avec pip
```bash
python train.py --config configs/default.yaml
```

### Avec le script
```bash
./run.sh configs/default.yaml
```

### Avec Docker
```bash
docker build -t tinyrec-lab:latest -f docker/Dockerfile .
docker run -v $(pwd)/data:/app/data -v $(pwd)/outputs:/app/outputs tinyrec-lab:latest
```

## Évaluation

### Évaluation simple (auto-détection du config)
```bash
uv run python evaluate.py --checkpoint outputs/trm_test.pt
```

Le script détecte automatiquement les dimensions du modèle depuis le checkpoint.

### Évaluation avec config spécifique
```bash
uv run python evaluate.py --checkpoint outputs/trm_test.pt --config configs/test.yaml
```

### Options avancées
```bash
# Évaluer sans EMA
uv run python evaluate.py --checkpoint outputs/trm_test.pt --no-ema

# Limiter le nombre de samples
uv run python evaluate.py --checkpoint outputs/trm_test.pt --max-samples 1000

# Évaluer sur le split train
uv run python evaluate.py --checkpoint outputs/trm_test.pt --split train --max-samples 500

# Changer la taille du batch
uv run python evaluate.py --checkpoint outputs/trm_test.pt --batch-size 32
```

## Configuration

Le fichier `configs/default.yaml` contient:

### Modèle
- `input_dim`: dimension d'entrée (ex: 81 pour Sudoku 9x9 flatten)
- `out_dim`: dimension de sortie (nombre de classes)
- `D`: dimension latente du modèle
- `Nsup`: nombre de super-steps
- `n`: nombre d'itérations internes par timestep
- `T`: nombre de timesteps

### Entraînement
- `batch_size`: taille du batch
- `lr`: learning rate
- `weight_decay`: weight decay pour AdamW
- `epochs`: nombre d'epochs
- `ema_decay`: decay pour Exponential Moving Average
- `out_model`: chemin de sauvegarde du modèle

## Adaptation pour d'autres datasets

1. Crée un nouveau loader dans `datasets/` (ex: `datasets/custom.py`)
2. Hérite de `torch.utils.data.Dataset`
3. Retourne des samples avec attributs `x` et `y`
4. Importe et utilise dans `train.py` et `evaluate.py`

Exemple:
```python
from datasets.custom import CustomDataset

train_ds = CustomDataset(cfg['data']['train_paths'])
```

