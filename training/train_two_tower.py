
import torch
import torch.nn as nn
import sys
import os
appendpath = os.path.dirname(os.path.abspath(__file__))
appendpath = os.path.join(appendpath, "..")
print(appendpath)
sys.path.append(appendpath)

from models.two_tower import TwoTower

model = TwoTower(256,256,64)
opt = torch.optim.Adam(model.parameters(),1e-3)
loss_fn = nn.BCEWithLogitsLoss()

for step in range(300):
    u = torch.randn(256,256)
    pi = torch.randn(256,256)
    ni = torch.randn(256,256)

    ue = model.user_emb(u)
    pe = model.item_emb(pi)
    ne = model.item_emb(ni)

    logits = torch.cat([(ue*pe).sum(1),(ue*ne).sum(1)])
    logits = torch.cat([(ue @ pe.T),(ue @ ne.T)])
    labels = torch.cat([torch.ones(256),torch.zeros(256)])

    loss = loss_fn(logits, labels)
    opt.zero_grad(); loss.backward(); opt.step()

    if step % 50 == 0:
        print("loss:", loss.item())

torch.save(model.state_dict(), "two_tower.pt")
