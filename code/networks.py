"""Graph neural networks on the evidence graph of legs and inputs, in PyTorch.

Every graph has 22 node slots: 10 legs and 12 inputs.  Seven message-passing schemes share the same
node encoder, read-out and training schedule, so that only the message step differs:

GCN, GraphSAGE, GIN, GAT          one kind of edge
R-GCN                             separate weights per input type and direction
HGT                               attention with weights per node type and per input type
relational sum-max network        messages between legs and inputs with sum and maximum aggregation

usage: python networks.py           writes results/networks.json and results/network_predictions.npz
"""
import json
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import xfe
from claims import HIDDEN, MECHANISMS, dataset, split

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
LEGS, INPUTS = 10, 12
TYPE = torch.arange(INPUTS) // 2
SCHEMES = ("GCN", "GraphSAGE", "GIN", "GAT", "R-GCN", "HGT", "sum-max")


def pack(claims):
    """Node features, leg-input adjacency and leg mask of a list of claims."""
    X = np.zeros((len(claims), LEGS, 4), np.float32)
    A = np.zeros((len(claims), LEGS, INPUTS), np.float32)
    M = np.zeros((len(claims), LEGS), np.float32)
    for i, c in enumerate(claims):
        K, zr = len(c.z), np.round(c.z, 1)
        X[i, :K, 0], X[i, :K, 1] = c.experiment == 0, c.experiment == 1
        X[i, :K, 2], X[i, :K, 3] = zr - 2.6, zr ** 2 / 10
        A[i, :K], M[i, :K] = c.seen, 1
    return tuple(map(torch.from_numpy, (X, A, M)))


class Message(nn.Module):
    """One round of messages from inputs to legs and from legs to inputs."""

    def __init__(self, scheme, h, heads=4):
        super().__init__()
        self.scheme, self.h, self.heads = scheme, h, heads
        if scheme == "R-GCN":
            self.up, self.down = nn.Parameter(torch.randn(6, h, h) / h ** 0.5), nn.Parameter(torch.randn(6, h, h) / h ** 0.5)
            self.own = nn.ModuleList([nn.Linear(h, h), nn.Linear(h, h)])
        elif scheme == "HGT":
            self.key, self.query, self.value = (nn.ModuleList([nn.Linear(h, h), nn.Linear(h, h)]) for _ in range(3))
            self.edge = nn.Parameter(torch.eye(h // heads).repeat(2, 6, heads, 1, 1) + 0.01 * torch.randn(2, 6, heads, h // heads, h // heads))
            self.out = nn.ModuleList([nn.Linear(h, h), nn.Linear(h, h)])
        elif scheme == "GAT":
            self.lin = nn.Linear(h, h)
            self.source, self.target = nn.Parameter(torch.randn(heads, h // heads) * 0.1), nn.Parameter(torch.randn(heads, h // heads) * 0.1)
        elif scheme == "GIN":
            self.eps = nn.Parameter(torch.zeros(1))
            self.mlp = nn.Sequential(nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h))
        elif scheme == "GraphSAGE":
            self.lin = nn.Linear(2 * h, h)
        elif scheme == "GCN":
            self.lin = nn.Linear(h, h)
        else:
            self.legs, self.inputs = nn.Linear(4 * h, h), nn.Linear(3 * h, h)

    def forward(self, H, G, A, mask):
        """H: legs (N, 10, h), G: inputs (N, 12, h), A: adjacency (N, 10, 12)."""
        At = A.transpose(1, 2)
        dl, di = A.sum(2, keepdim=True), At.sum(2, keepdim=True)
        if self.scheme == "GCN":                                 # self-loops and symmetric normalisation
            a, b = (dl + 1) ** -0.5, (di + 1) ** -0.5
            h = self.lin(H * a * a + a * (A @ (G * b)))
            g = self.lin(G * b * b + b * (At @ (H * a)))
        elif self.scheme == "GraphSAGE":
            h = self.lin(torch.cat([H, A @ G / dl.clamp(min=1)], -1))
            g = self.lin(torch.cat([G, At @ H / di.clamp(min=1)], -1))
        elif self.scheme == "GIN":
            h, g = self.mlp((1 + self.eps) * H + A @ G), self.mlp((1 + self.eps) * G + At @ H)
        elif self.scheme == "GAT":
            h, g = self._gat(H, G, A), self._gat(G, H, At)
        elif self.scheme == "R-GCN":
            up, down = self.up[TYPE], self.down[TYPE]            # one matrix per input column
            h = self.own[0](H) + torch.einsum("nkj,njd,jde->nke", A, G, up) / dl.clamp(min=1)
            g = self.own[1](G) + torch.einsum("nkj,nkd,jde->nje", A, H, down) / di.clamp(min=1)
        elif self.scheme == "HGT":
            h, g = self._hgt(H, G, A, 0), self._hgt(G, H, At, 1)
        else:
            low = torch.finfo(H.dtype).min
            top_l = torch.where(A[..., None] > 0, G[:, None], low).amax(2).clamp(min=0)
            top_i = torch.where(At[..., None] > 0, H[:, None], low).amax(2).clamp(min=0)
            total = (H * mask).sum(1, keepdim=True).expand_as(H) / 5
            h = self.legs(torch.cat([H, A @ G / 3, top_l, total], -1))
            g = self.inputs(torch.cat([G, At @ H / 3, top_i], -1))
        return (H + F.relu(h)) * mask, G + F.relu(g)

    def _gat(self, target, source, A):
        n, t, s = A.shape
        a = self.lin(target).view(n, t, self.heads, -1)
        b = self.lin(source).view(n, s, self.heads, -1)
        score = F.leaky_relu((a * self.target).sum(-1)[:, :, None] + (b * self.source).sum(-1)[:, None], 0.2)
        score = score.masked_fill(A[..., None] == 0, -1e9)
        own = F.leaky_relu((a * self.target).sum(-1) + (a * self.source).sum(-1), 0.2)[:, :, None]
        w = torch.softmax(torch.cat([score, own], 2), 2)         # the node itself is one of its neighbours
        return (torch.einsum("ntsh,nshd->nthd", w[:, :, :s], b) + w[:, :, s:].transpose(2, 3) * a).reshape(n, t, -1)

    def _hgt(self, target, source, A, side):
        n, t, s = A.shape
        q = self.query[side](target).view(n, t, self.heads, -1)
        k = self.key[1 - side](source).view(n, s, self.heads, -1)
        v = self.value[1 - side](source).view(n, s, self.heads, -1)
        W = self.edge[side][TYPE]                                # (12, heads, d, d)
        if side == 0:                                            # inputs are the source
            k = torch.einsum("nshd,shde->nshe", k, W)
            score = torch.einsum("nthe,nshe->ntsh", q, k)
        else:
            q = torch.einsum("nthe,thde->nthd", q, W)
            score = torch.einsum("nthd,nshd->ntsh", q, k)
        score = (score / k.shape[-1] ** 0.5).masked_fill(A[..., None] == 0, -1e9)
        w = torch.softmax(score, 2) * (A.sum(2) > 0)[:, :, None, None]
        return self.out[side](torch.einsum("ntsh,nshd->nthd", w, v).reshape(n, t, -1))


class Network(nn.Module):
    def __init__(self, scheme, h=64, rounds=3, drop=0.2):
        super().__init__()
        self.leg, self.input = nn.Linear(4, h), nn.Linear(8, h)
        self.rounds = nn.ModuleList([Message(scheme, h) for _ in range(rounds)])
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(5 * h, h), nn.ReLU(), nn.Linear(h, 3))
        eye = torch.zeros(INPUTS, 8)
        eye[torch.arange(INPUTS), TYPE], eye[torch.arange(INPUTS), 6 + torch.arange(INPUTS) % 2] = 1, 1
        self.register_buffer("kind", eye)

    def forward(self, X, A, M):
        mask = M[..., None]
        H = F.relu(self.leg(X)) * mask
        G = F.relu(self.input(self.kind)).expand(len(X), -1, -1)
        for layer in self.rounds:
            H, G = layer(H, G, A, mask)
        used = (A.sum(1) > 0).float()[..., None]
        return self.head(torch.cat([H.sum(1) / 5, H.amax(1), (G * used).sum(1) / 6, (G * used).amax(1), G.amax(1)], -1))


def fit(scheme, train, y_train, validation, y_validation, seed, epochs=40, batch=150, lr=2e-3):
    """Adam with a cosine schedule; the epoch with the best validation accuracy is kept."""
    torch.manual_seed(seed)
    net = Network(scheme)
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * (len(y_train) // batch))
    target, best = torch.from_numpy(y_train.astype(np.int64)), (0.0, None)
    for _ in range(epochs):
        net.train()
        for index in torch.randperm(len(y_train)).split(batch):
            loss = F.cross_entropy(net(*(t[index] for t in train)), target[index])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
        accuracy = float((predict(net, validation) == y_validation).mean())
        if accuracy > best[0]:
            best = (accuracy, {k: v.clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[1])
    return net, best[0]


@torch.no_grad()
def predict(net, data):
    net.eval()
    return torch.cat([net(*(t[i:i + 1000] for t in data)).argmax(1) for i in range(0, len(data[0]), 1000)]).numpy()


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261241)                       # the claims and the split of train.py
    claims, y = dataset(4000, HIDDEN, rng)
    tr, va, te = split(y, rng)
    sets = [pack([claims[i] for i in part]) for part in (tr, va, te)]
    new = {}
    r2 = np.random.default_rng(20261243)
    for rate in (0.0, 0.1, 0.25, 0.4, 0.55):
        new[f"rate {rate}"] = dataset(600, rate, r2)
    r3 = np.random.default_rng(20261249)
    for name, hide in MECHANISMS.items():
        new[name] = dataset(600, hide, r3)
    packed = {k: pack(v[0]) for k, v in new.items()}
    out, keep = {}, dict(y=y[te])
    for scheme in SCHEMES:
        runs = []
        with xfe.Cost() as cost:
            for seed in range(5):
                net, validation = fit(scheme, sets[0], y[tr], sets[1], y[va], seed)
                p = predict(net, sets[2])
                runs.append((validation, float((p == y[te]).mean()), net, p))
        best = max(runs, key=lambda r: r[0])
        out[scheme] = dict(parameters=sum(p.numel() for p in best[2].parameters()), validation=[r[0] for r in runs], test=[r[1] for r in runs],
                           best=xfe.bootstrap(best[3] == y[te], np.random.default_rng(1)), mean=float(np.mean([r[1] for r in runs])),
                           sd=float(np.std([r[1] for r in runs], ddof=1)), seconds_per_fit=cost.seconds / 5,
                           new={k: float((predict(best[2], packed[k]) == new[k][1]).mean()) for k in new})
        keep[scheme] = best[3].astype(np.int8)
        print(scheme, {k: v for k, v in out[scheme].items() if k != "new"}, flush=True)
    with open(os.path.join(RESULTS, "networks.json"), "w") as f:
        json.dump(out, f, indent=1)
    np.savez_compressed(os.path.join(RESULTS, "network_predictions.npz"), **keep)


if __name__ == "__main__":
    main()
