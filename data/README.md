# Dataset Sudoku

## Source

Ce projet utilise le dataset [sapientinc/sudoku-extreme](https://huggingface.co/datasets/sapientinc/sudoku-extreme) depuis Hugging Face.

### Caractéristiques

- **4.25M puzzles** au total
- Train: 3.83M puzzles
- Test: 423k puzzles
- Mix de puzzles faciles (1.1M) et difficiles (3.1M)
- Rating basé sur le nombre de backtracks nécessaires

### Format

Chaque puzzle est une chaîne de 81 caractères représentant la grille 9×9 en row-major order:
- Chiffres 1-9: valeurs connues
- Point `.`: cases vides

Le dataset est téléchargé automatiquement par Hugging Face Datasets.

## Maze

Les fichiers `.npz` doivent contenir:
- `maze`: array de shape `(N, H, W)` représentant le labyrinthe
- `solution`: array de shape `(N,)` avec labels de solution

## ARC

Les fichiers `.json` suivent le format ARC standard:
```json
{
  "train": [
    {
      "input": [[0, 1], [1, 0]],
      "output": [[1, 0], [0, 1]]
    }
  ]
}
```

