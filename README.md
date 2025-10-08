# TinyRecLab

Implementation complète du papier *"Less is More: Recursive Reasoning with Tiny Networks"* (TRM).

## Structure

- `models/trm.py`: modèle TRM core
- `datasets/`: loaders pour Sudoku/Maze/ARC
- `tools/ema.py`: Exponential Moving Average
- `train.py`: script d'entraînement
- `evaluate.py`: script d'évaluation
- `configs/`: configurations YAML

## Quickstart

```bash
# Installation avec uv (recommandé)
uv add torch pyyaml numpy tqdm

# Entraînement
uv run python train.py --config configs/default.yaml

# Ou avec pip
pip install -r requirements.txt
python train.py --config configs/default.yaml

# Ou avec Docker
docker build -t tinyrec-lab:latest -f docker/Dockerfile .
docker run tinyrec-lab:latest
```

## Configuration

Ajuste `configs/default.yaml` selon ton dataset:
- `input_dim`: dimension d'entrée (ex: 81 pour Sudoku 9x9)
- `out_dim`: nombre de classes
- `D`: dimension latente
- `Nsup`, `n`, `T`: hyperparamètres de récursion

## Datasets

Adapte les loaders dans `datasets/` selon le format de tes données:
- `sudoku.py`: grilles de Sudoku
- `maze.py`: problèmes de maze solving
- `arc.py`: ARC (Abstraction and Reasoning Corpus)

