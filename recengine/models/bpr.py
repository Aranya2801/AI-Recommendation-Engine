import numpy as np
import torch
from torch import nn

from .torch_base import TorchRecommender, sample_negatives_for


class _MF(nn.Module):
    def __init__(self, n_users, n_items, f):
        super().__init__()
        self.U = nn.Embedding(n_users, f)
        self.V = nn.Embedding(n_items, f)
        self.b = nn.Embedding(n_items, 1)
        nn.init.normal_(self.U.weight, std=0.01)
        nn.init.normal_(self.V.weight, std=0.01)
        nn.init.zeros_(self.b.weight)

    def forward(self, u, i):
        return (self.U(u) * self.V(i)).sum(-1) + self.b(i).squeeze(-1)


class BPRMF(TorchRecommender):
    """Matrix factorisation trained with the BPR pairwise loss (Rendle et al., UAI 2009)."""

    name = "BPR-MF"

    def __init__(self, factors: int = 64, reg: float = 1e-5, epochs: int = 50,
                 lr: float = 1e-3, batch_size: int = 4096, **kw):
        super().__init__(epochs=epochs, lr=lr, batch_size=batch_size, **kw)
        self.factors = factors
        self.reg = reg

    def _build(self, split, include_valid):
        X = split.matrix(include_valid).tocoo()
        self._n_items = split.n_items
        self._u, self._i = X.row.astype(np.int64), X.col.astype(np.int64)
        self._seen = split.matrix(include_valid).toarray().astype(bool)
        self._net = _MF(split.n_users, split.n_items, self.factors).to(self.device)
        self._opt = torch.optim.Adam(self._net.parameters(), lr=self.lr)

    def _train_epoch(self, rng):
        perm = rng.permutation(len(self._u))
        total = 0.0
        for s in range(0, len(perm), self.batch_size):
            b = perm[s:s + self.batch_size]
            u, i = self._u[b], self._i[b]
            j = sample_negatives_for(u, self._n_items, self._seen, rng)
            u, i, j = (torch.from_numpy(a).to(self.device) for a in (u, i, j))
            diff = self._net(u, i) - self._net(u, j)
            loss = -nn.functional.logsigmoid(diff).mean()
            reg = (self._net.U(u).pow(2).sum() + self._net.V(i).pow(2).sum()
                   + self._net.V(j).pow(2).sum()) / len(b)
            loss = loss + self.reg * reg
            self._opt.zero_grad()
            loss.backward()
            self._opt.step()
            total += loss.item() * len(b)
        return total / len(perm)

    def _score(self, users):
        u = torch.from_numpy(users).to(self.device)
        net = self._net
        return net.U(u) @ net.V.weight.T + net.b.weight.T
