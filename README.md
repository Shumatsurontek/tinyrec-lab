# TinyRecLab

Implementation complète du papier *"Less is More: Recursive Reasoning with Tiny Networks"* (TRM).

## Features

✓ Modèle TRM complet avec récursion
✓ Dataset Sudoku Extreme (4.25M puzzles) depuis Hugging Face
✓ EMA (Exponential Moving Average)
✓ Scripts d'entraînement et évaluation
✓ Support CPU et GPU/MPS
✓ Configuration YAML flexible

## Structure

- `models/trm.py`: modèle TRM core
- `data_loaders/`: loaders pour Sudoku/Maze/ARC
- `tools/ema.py`: Exponential Moving Average
- `train.py`: script d'entraînement
- `evaluate.py`: script d'évaluation
- `configs/`: configurations YAML

Voir [SETUP.md](SETUP.md) pour les instructions détaillées.

## Quickstart

```bash
# Installation
uv add torch pyyaml numpy tqdm datasets

# Authentification Hugging Face
uv run huggingface-cli login

# Test rapide (1000 samples, 2 epochs)
uv run python train.py --config configs/test.yaml

# Évaluation
uv run python evaluate.py --checkpoint outputs/trm_test.pt

# Entraînement complet
uv run python train.py --config configs/default.yaml
```

## Dataset

Utilise [sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme):
- **3.83M** puzzles d'entraînement
- **423k** puzzles de test
- Mix facile/difficile avec ratings
- Téléchargement automatique via Hugging Face

## Documentation

- [SETUP.md](SETUP.md) - Instructions d'installation détaillées
- [USAGE.md](USAGE.md) - Guide d'utilisation
- [data/README.md](data/README.md) - Format des données

