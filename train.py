import argparse
from pathlib import Path
from typing import Any

import yaml
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from models.trm import TRM
from tools.ema import EMA
from data_loaders.sudoku import SudokuDataset


def load_config(config_path: Path) -> dict[str, Any]:
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_dataloaders(
    cfg: dict[str, Any]
) -> tuple[DataLoader, DataLoader]:
    train_ds = SudokuDataset(
        split=cfg['data']['train_split'],
        max_samples=cfg['data'].get('max_train_samples')
    )
    val_ds = SudokuDataset(
        split=cfg['data']['test_split'],
        max_samples=cfg['data'].get('max_test_samples')
    )
    
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg['training']['batch_size'],
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg['training']['batch_size'],
        shuffle=False,
        num_workers=2,
        pin_memory=True
    )
    
    return train_loader, val_loader


def train_epoch(
    model: TRM,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    ema: EMA,
    cfg: dict[str, Any],
    device: torch.device
) -> float:
    model.train()
    total_loss = 0.0
    
    for batch in tqdm(loader, desc="Training"):
        x = batch['x'].to(device)
        y = batch['y'].to(device)
        
        out = model(
            x,
            y_target=y,
            compute_loss=True,
            Nsup=cfg['model']['Nsup'],
            n=cfg['model']['n'],
            T=cfg['model']['T'],
            detach_internal=True
        )
        
        loss = out.loss
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        ema.update()
        
        total_loss += loss.item() * x.size(0)
    
    return total_loss / len(loader.dataset)


def validate(
    model: TRM,
    loader: DataLoader,
    device: torch.device
) -> float:
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(loader, desc="Validation"):
            x = batch['x'].to(device)
            y = batch['y'].to(device)
            
            out = model(x, compute_loss=False)
            preds = out.logits.argmax(dim=-1)
            correct += (preds == y).sum().item()
            total += y.numel()
    
    return correct / total


def train(cfg: dict[str, Any]) -> None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    train_loader, val_loader = create_dataloaders(cfg)
    
    model = TRM(
        input_dim=cfg['model']['input_dim'],
        out_dim=cfg['model']['out_dim'],
        D=cfg['model']['D']
    ).to(device)
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg['training']['lr'],
        weight_decay=cfg['training']['weight_decay']
    )
    
    ema = EMA(model, decay=cfg['training'].get('ema_decay', 0.9995))
    
    out_path = Path(cfg['training']['out_model'])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    for epoch in range(cfg['training']['epochs']):
        train_loss = train_epoch(model, train_loader, optimizer, ema, cfg, device)
        print(f"Epoch {epoch} | Train loss: {train_loss:.4f}")
        
        ema.apply_shadow()
        val_acc = validate(model, val_loader, device)
        print(f"Epoch {epoch} | Val acc: {val_acc:.4f}")
        ema.restore()
    
    torch.save(model.state_dict(), out_path)
    torch.save(ema.shadow, str(out_path) + '.ema')
    print(f"Model saved to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    args = parser.parse_args()
    
    cfg = load_config(Path(args.config))
    train(cfg)


if __name__ == '__main__':
    main()

