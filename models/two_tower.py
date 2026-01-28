
import torch
import torch.nn as nn

class Tower(nn.Module):
    def __init__(self, d, e):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d,128),
            nn.ReLU(),
            nn.Linear(128,e)
        )

    def forward(self, x):
        return self.net(x)

class TwoTower(nn.Module):
    def __init__(self, ud, id, e):
        super().__init__()
        self.user = Tower(ud,e)
        self.item = Tower(id,e)

    def user_emb(self, x):
        return self.user(x)

    def item_emb(self, x):
        return self.item(x)
