"""LSTM model, training loop and prediction helpers (imports torch)."""
import numpy as np
import torch
from torch import nn

torch.set_num_threads(4)
MAX_EPOCHS, PATIENCE, BATCH = 30, 5, 256


class Net(nn.Module):
    def __init__(self, d_seq, d_static, hidden, layers, dropout):
        super().__init__()
        self.lstm = nn.LSTM(d_seq, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.head = nn.Sequential(nn.Linear(hidden + d_static, hidden), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 1))

    def forward(self, seq, static):
        h = self.lstm(seq)[0][:, -1]
        return self.head(torch.cat([h, static], 1)).squeeze(1)


def tens(d):
    return torch.tensor(d["seq"]), torch.tensor(d["static"])


def predict(net, d, batch=2048):
    net.eval()
    seq, st = tens(d)
    with torch.no_grad():
        return torch.cat([net(seq[i:i + batch], st[i:i + batch]) for i in range(0, len(seq), batch)]).numpy()


def fit(data, scale_y, cfg, seed):
    torch.manual_seed(seed)
    tr = data["train"]
    net = Net(tr["seq"].shape[2], tr["static"].shape[1], cfg["hidden"], cfg["layers"], cfg["dropout"])
    opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    loss_fn = nn.HuberLoss(delta=1.0)
    seq, st = tens(tr)
    yz = torch.tensor(tr["y"] / scale_y[tr["site"]])
    best, state, bad = np.inf, None, 0
    for _ in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(seq))
        for i in range(0, len(perm), BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss_fn(net(seq[b], st[b]), yz[b]).backward()
            opt.step()
        v = np.abs(predict(net, data["val"]) * scale_y[data["val"]["site"]] - data["val"]["y"]).mean()
        if v < best - 1e-4:
            best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(state)
    return net, best
