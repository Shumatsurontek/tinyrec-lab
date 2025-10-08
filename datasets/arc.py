from pathlib import Path
from typing import Optional, Callable
import json

import torch
import numpy as np
from torch.utils.data import Dataset


class ARCDataset(Dataset):
    def __init__(
        self, 
        path_list: list[str], 
        transform: Optional[Callable] = None,
        max_grid_size: int = 30
    ) -> None:
        super().__init__()
        self.samples: list[dict[str, np.ndarray]] = []
        self.transform = transform
        self.max_grid_size = max_grid_size
        
        for path_str in path_list:
            path = Path(path_str)
            if not path.exists():
                continue
                
            if path.is_file() and path.suffix == '.json':
                self._load_json(path)
            elif path.is_dir():
                for file_path in path.glob('**/*.json'):
                    self._load_json(file_path)

    def _load_json(self, file_path: Path) -> None:
        with open(file_path, 'r') as f:
            data = json.load(f)
            
        for task in data.get('train', []):
            input_grid = np.array(task['input'], dtype=np.float32)
            output_grid = np.array(task['output'], dtype=np.float32)
            
            input_padded = self._pad_grid(input_grid)
            output_padded = self._pad_grid(output_grid)
            
            self.samples.append({
                'x': input_padded,
                'y': output_padded
            })

    def _pad_grid(self, grid: np.ndarray) -> np.ndarray:
        h, w = grid.shape
        padded = np.zeros((self.max_grid_size, self.max_grid_size), dtype=np.float32)
        padded[:h, :w] = grid
        return padded

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        x = torch.tensor(sample['x'], dtype=torch.float32).flatten()
        y = torch.tensor(sample['y'], dtype=torch.float32).flatten()
        
        if self.transform:
            x = self.transform(x)
            
        return {'x': x, 'y': y}

