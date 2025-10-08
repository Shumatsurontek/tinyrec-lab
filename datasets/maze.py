from pathlib import Path
from typing import Optional, Callable

import torch
import numpy as np
from torch.utils.data import Dataset


class MazeDataset(Dataset):
    def __init__(
        self, 
        path_list: list[str], 
        transform: Optional[Callable] = None
    ) -> None:
        super().__init__()
        self.samples: list[dict[str, np.ndarray]] = []
        self.transform = transform
        
        for path_str in path_list:
            path = Path(path_str)
            if not path.exists():
                continue
                
            if path.is_file():
                self._load_file(path)
            elif path.is_dir():
                for file_path in path.glob('**/*.npz'):
                    self._load_file(file_path)

    def _load_file(self, file_path: Path) -> None:
        data = np.load(file_path)
        n_samples = len(data['maze'])
        for i in range(n_samples):
            self.samples.append({
                'x': data['maze'][i],
                'y': data['solution'][i]
            })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx]
        x = torch.tensor(sample['x'], dtype=torch.float32).flatten()
        y = torch.tensor(sample['y'], dtype=torch.long)
        
        if self.transform:
            x = self.transform(x)
            
        return {'x': x, 'y': y}

