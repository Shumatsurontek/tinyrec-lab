from typing import Optional

import torch
import torch.nn as nn


class EMA:
    __slots__ = ('model', 'decay', 'device', 'shadow', 'backup')
    
    def __init__(
        self, 
        model: nn.Module, 
        decay: float = 0.9995, 
        device: Optional[torch.device] = None
    ) -> None:
        self.model = model
        self.decay = decay
        self.device = device
        self.shadow: dict[str, torch.Tensor] = {}
        self.backup: dict[str, torch.Tensor] = {}
        
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone()

    def update(self) -> None:
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in self.shadow:
                raise KeyError(f"Parameter {name} not found in EMA shadow")
            
            new_val = (1.0 - self.decay) * param.detach() + self.decay * self.shadow[name]
            self.shadow[name] = new_val.clone()

    def apply_shadow(self) -> None:
        self.backup = {}
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
                
            self.backup[name] = param.detach().clone()
            param.data.copy_(self.shadow[name].data)

    def restore(self) -> None:
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
                
            param.data.copy_(self.backup[name].data)
        self.backup = {}

