from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TRMOutput:
    logits: torch.Tensor
    q_logits: torch.Tensor
    loss: Optional[torch.Tensor] = None


class TinyBlock(nn.Module):
    __slots__ = ('fc1', 'act', 'fc2')
    
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class TRM(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        out_dim: int, 
        D: int = 128, 
        hidden: int = 256
    ) -> None:
        super().__init__()
        self.D = D
        self.input_emb = nn.Linear(input_dim, D)
        self.y_init = nn.Parameter(torch.randn(D))
        self.z_init = nn.Parameter(torch.randn(D))

        self.g = nn.Sequential(
            nn.Linear(D * 3, hidden),
            nn.GELU(),
            nn.Linear(hidden, D)
        )
        
        self.h = nn.Sequential(
            nn.Linear(D * 2, hidden),
            nn.GELU(),
            nn.Linear(hidden, D)
        )
        
        self.out_head = nn.Linear(D, out_dim)
        self.q_head = nn.Linear(D, 2)

    def forward(
        self,
        x_raw: torch.Tensor,
        y_target: Optional[torch.Tensor] = None,
        Nsup: int = 4,
        n: int = 6,
        T: int = 3,
        detach_internal: bool = True,
        compute_loss: bool = False,
    ) -> TRMOutput:
        x = self.input_emb(x_raw)
        B = x.shape[0]
        y = self.y_init.unsqueeze(0).expand(B, -1).clone()
        z_init = self.z_init.unsqueeze(0).expand(B, -1).clone()
        
        total_loss = torch.tensor(0.0, device=x.device)
        halt_loss = torch.tensor(0.0, device=x.device)

        for sup in range(Nsup):
            z = z_init
            for t in range(T):
                for i in range(n):
                    inp = torch.cat([x, y, z], dim=-1)
                    is_final_step = (i == n - 1) and (t == T - 1) and (sup == Nsup - 1)
                    
                    if is_final_step and not detach_internal:
                        z = z + self.g(inp)
                    else:
                        with torch.no_grad():
                            z = z + self.g(inp)
                            
                y = y + self.h(torch.cat([y, z], dim=-1))

            logits = self.out_head(y)
            q_logits = self.q_head(z)

            if compute_loss and y_target is not None:
                loss = F.cross_entropy(logits, y_target)
                total_loss = total_loss + loss
                preds = logits.argmax(dim=-1)
                halt_target = (preds == y_target).long()
                halt_loss = halt_loss + F.cross_entropy(q_logits, halt_target)

            z_init = z.detach()
            y = y.detach()

        final_loss = total_loss + 0.5 * halt_loss if compute_loss else None
        return TRMOutput(logits=logits, q_logits=q_logits, loss=final_loss)

