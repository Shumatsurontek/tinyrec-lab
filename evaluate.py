import argparse
from pathlib import Path
from typing import Any

import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.trm import TRM
from data_loaders.sudoku import SudokuDataset


def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def infer_config_from_checkpoint(checkpoint_path: Path) -> dict[str, Any]:
    """Tente de déduire les dimensions depuis le checkpoint."""
    state_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    
    input_dim = state_dict['input_emb.weight'].shape[1]
    out_dim = state_dict['out_head.weight'].shape[0]
    D = state_dict['input_emb.weight'].shape[0]
    
    return {
        'model': {
            'input_dim': input_dim,
            'out_dim': out_dim,
            'D': D
        }
    }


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
        ema_weights = torch.load(checkpoint_path.with_suffix('.pt.ema'), weights_only=True)
        for name, param in model.named_parameters():
            if name in ema_weights:
                param.data.copy_(ema_weights[name])
    else:
        state_dict = torch.load(checkpoint_path, weights_only=True)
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
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--config', type=str, default=None)
    parser.add_argument('--use-ema', action='store_true', default=True)
    parser.add_argument('--no-ema', dest='use_ema', action='store_false')
    parser.add_argument('--split', type=str, default='test')
    parser.add_argument('--max-samples', type=int, default=None)
    parser.add_argument('--batch-size', type=int, default=64)
    args = parser.parse_args()
    
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    if args.config:
        cfg = load_config(Path(args.config))
    else:
        print("No config provided, inferring from checkpoint...")
        cfg_model = infer_config_from_checkpoint(checkpoint_path)
        cfg = {
            'model': cfg_model['model'],
            'training': {'batch_size': args.batch_size},
            'data': {
                'test_split': args.split,
                'max_test_samples': args.max_samples
            }
        }
        print(f"Inferred: D={cfg['model']['D']}, input_dim={cfg['model']['input_dim']}, out_dim={cfg['model']['out_dim']}")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    model = load_model(checkpoint_path, cfg, use_ema=args.use_ema)
    
    test_ds = SudokuDataset(
        split=cfg['data']['test_split'],
        max_samples=cfg['data'].get('max_test_samples') or args.max_samples
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    results = evaluate(model, test_loader, device)
    
    print(f"\nEvaluation Results:")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Using EMA: {args.use_ema}")
    print(f"Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.2f}%)")
    print(f"Correct: {results['correct']}/{results['total']}")


if __name__ == '__main__':
    main()
