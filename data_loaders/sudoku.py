from pathlib import Path
from typing import Optional, Callable

import torch
import numpy as np
from torch.utils.data import Dataset
from datasets import load_dataset


class SudokuDataset(Dataset):
    def __init__(
        self, 
        split: str = 'train',
        transform: Optional[Callable] = None,
        max_samples: Optional[int] = None
    ) -> None:
        super().__init__()
        self.transform = transform
        
        try:
            dataset = load_dataset('sapientinc/sudoku-extreme', split=split)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load dataset 'sapientinc/sudoku-extreme'. "
                f"You may need to authenticate with: huggingface-cli login\n"
                f"Original error: {e}"
            ) from e
        
        if max_samples:
            dataset = dataset.select(range(min(max_samples, len(dataset))))
        
        self.samples = dataset

    def _parse_puzzle(self, puzzle_str: str) -> np.ndarray:
        grid = np.array([int(c) if c.isdigit() else 0 for c in puzzle_str], dtype=np.float32)
        return grid

    def _parse_solution(self, solution_str: str) -> np.ndarray:
        return np.array([int(c) for c in solution_str], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        
        x = self._parse_puzzle(sample['question'])
        solution = self._parse_solution(sample['answer'])
        rating = sample['rating']
        
        rating_class = min(rating // 10, 8)
        
        x_tensor = torch.from_numpy(x)
        y_tensor = torch.tensor(rating_class, dtype=torch.long)
        
        if self.transform:
            x_tensor = self.transform(x_tensor)
            
        return {'x': x_tensor, 'y': y_tensor}
