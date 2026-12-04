import numpy as np
import torch
from torch import nn

from .torch_base import TorchRecommender, sample_negatives_for


class _NeuMF(nn.Module):
    def __init__(self, n_users, n_items, gmf_dim, mlp_dims, dropout):
        super().__init__()
        self.gu = nn.Embedding(n_users, gmf_dim)
        self.gi = nn.Embedding(n_items, gmf_dim)
        emb = mlp_dims[0] // 2
        self.mu = nn.Embedding(n_users, emb)
        self.mi = nn.Embedding(n_items, emb)
        layers = []
        for a, b in zip(mlp_dims[:-1], mlp_dims[1:]):
            layers += [nn.Linear(a, b), nn.ReLU(), nn.Dropout(dropout)]
        self.mlp = nn.Sequential(*layers)
        self.out = nn.Linear(gmf_dim + mlp_dims[-1], 1)
        for e in (self.gu, self.gi, self.mu, self.mi):
            nn.init.normal_(e.weight, std=0.01)

    def forward(self, u, i):
        g = self.gu(u) * self.gi(i)
        m = self.mlp(torch.cat([self.mu(u), self.mi(i)], -1))
        return self.out(torch.cat([g, m], -1)).squeeze(-1)


class NeuMF(TorchRecommender):
    """Neural Collaborative Filtering, the NeuMF variant (He et al., WWW 2017).

    Trained pointwise with BCE and `n_neg` sampled negatives per positive like
    the paper. I skip the GMF/MLP pre-training step; the paper reports it adds
    a bit, but none of the re-implementations I looked at needed it to match
    the reported numbers.
    """

    name = "NeuMF"

    def __init__(self, gmf_dim: int = 32, mlp_dims=(64, 32, 16), n_neg: int = 4,
                 dropout: float = 0.0, weight_decay: float = 0.0, epochs: int = 20,
                 lr: float = 1e-3, batch_size: int = 2048, **kw):
        super().__init__(epochs=epochs, lr=lr, batch_size=batch_size, **kw)
        self.gmf_dim = gmf_dim
        self.mlp_dims = tuple(mlp_dims)
        self.n_neg = n_neg
        self.dropout = dropout
        self.weight_decay = weight_decay

    def _build(self, split, include_valid):
        X = split.matrix(include_valid).tocoo()
        self._n_items = split.n_items
        self._u, self._i = X.row.astype(np.int64), X.col.astype(np.int64)
        self._seen = split.matrix(include_valid).toarray().astype(bool)
        self._net = _NeuMF(split.n_users, split.n_items, self.gmf_dim,
                           self.mlp_dims, self.dropout).to(self.device)
        self._opt = torch.optim.Adam(self._net.parameters(), lr=self.lr,
                                     weight_decay=self.weight_decay)

    def _train_epoch(self, rng):
        users = np.repeat(self._u, self.n_neg)
        negs = sample_negatives_for(users, self._n_items, self._seen, rng)
        u = np.concatenate([self._u, users])
        i = np.concatenate([self._i, negs])
        y = np.concatenate([np.ones(len(self._u)), np.zeros(len(users))]).astype(np.float32)
        perm = rng.permutation(len(u))
        lossf = nn.BCEWithLogitsLoss()
        total = 0.0
        for s in range(0, len(perm), self.batch_size):
            b = perm[s:s + self.batch_size]
            ub, ib, yb = (torch.from_numpy(a[b]).to(self.device) for a in (u, i, y))
            loss = lossf(self._net(ub, ib), yb)
            self._opt.zero_grad()
            loss.backward()
            self._opt.step()
            total += loss.item() * len(b)
        return total / len(perm)

    def _score(self, users):
        n = self._n_items
        u = torch.from_numpy(np.repeat(users, n)).to(self.device)
        i = torch.arange(n, device=self.device).repeat(len(users))
        return self._net(u, i).view(len(users), n)
