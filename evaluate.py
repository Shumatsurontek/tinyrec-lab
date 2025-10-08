import argparse
from pathlib import Path
from typing import Any

import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.trm import TRM
from datasets.sudoku import SudokuDataset


def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def load_model(
    checkpoint_path: Path,
    cfg: dict[str, Any],
    use_ema: bool = True
) -> TRM:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = TRM(
        input_dim=cfg['model']['input_dim'],
        out_dim=cfg['model']['out_dim'],
        D=cfg['model']['D']
    ).to(device)
    
    if use_ema and checkpoint_path.with_suffix('.pt.ema').exists():
        ema_weights = torch.load(checkpoint_path.with_suffix('.pt.ema'))
        for name, param in model.named_parameters():
            if name in ema_weights:
                param.data.copy_(ema_weights[name])
    else:
        state_dict = torch.load(checkpoint_path)
        model.load_state_dict(state_dict)
    
    return model


def evaluate(
    model: TRM,
    loader: DataLoader,
    device: torch.device
) -> dict[str, float]:
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating"):
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            
            out = model(x, compute_loss=False)
            preds = out.logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += y.numel()
    
    accuracy = correct / total
    return {'accuracy': accuracy, 'correct': correct, 'total': total}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--use-ema', action='store_true', default=True)
    args = parser.parse_args()
    
    cfg = load_config(Path(args.config))
    checkpoint_path = Path(args.checkpoint)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = load_model(checkpoint_path, cfg, use_ema=args.use_ema)
    
    test_ds = SudokuDataset(cfg['data']['val_paths'])
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    results = evaluate(model, test_loader, device)
    
    print(f"\nEvaluation Results:")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Correct: {results['correct']}/{results['total']}")


if __name__ == '__main__':
    main()

