"""Script pour créer des données factices de test."""
from pathlib import Path

import numpy as np


def create_dummy_sudoku() -> None:
    """Crée des données Sudoku factices pour tester le pipeline."""
    train_path = Path('data/sudoku/train')
    val_path = Path('data/sudoku/val')
    
    train_path.mkdir(parents=True, exist_ok=True)
    val_path.mkdir(parents=True, exist_ok=True)
    
    n_train = 100
    n_val = 20
    
    x_train = np.random.randint(0, 10, size=(n_train, 9, 9)).astype(np.float32)
    y_train = np.random.randint(0, 9, size=(n_train,)).astype(np.int64)
    
    x_val = np.random.randint(0, 10, size=(n_val, 9, 9)).astype(np.float32)
    y_val = np.random.randint(0, 9, size=(n_val,)).astype(np.int64)
    
    np.savez(train_path / 'dummy.npz', x=x_train, y=y_train)
    np.savez(val_path / 'dummy.npz', x=x_val, y=y_val)
    
    print(f'✓ Created {n_train} training samples in {train_path}')
    print(f'✓ Created {n_val} validation samples in {val_path}')


if __name__ == '__main__':
    create_dummy_sudoku()

