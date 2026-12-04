from __future__ import annotations

import time

import numpy as np
import torch

from .base import Recommender


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


class TorchRecommender(Recommender):
    """Shared training loop bits for the neural models.

    Subclasses implement _build(split, include_valid), _train_epoch(rng) and
    _score(users). `callback(epoch, model)` is called every `eval_every`
    epochs and is how the tuning script tracks validation NDCG per epoch. The
    number of epochs is then treated as a hyperparameter for the final run,
    so the test set is never used for early stopping.
    """

    def __init__(self, epochs: int = 20, lr: float = 1e-3, batch_size: int = 1024,
                 seed: int = 0, device: str = "cpu", verbose: bool = False):
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.seed = seed
        self.device = device
        self.verbose = verbose

    def fit(self, split, include_valid=False, callback=None, eval_every: int = 5):
        seed_everything(self.seed)
        rng = np.random.default_rng(self.seed)
        self._build(split, include_valid)
        self.history = []
        for ep in range(1, self.epochs + 1):
            t0 = time.time()
            self._net.train()
            loss = self._train_epoch(rng)
            if self.verbose:
                print(f"  [{self.name}] epoch {ep:3d} loss {loss:.4f} ({time.time() - t0:.1f}s)")
            if callback is not None and (ep % eval_every == 0 or ep == self.epochs):
                self._net.eval()
                self.history.append((ep, loss, callback(ep, self)))
        self._net.eval()
        return self

    @torch.no_grad()
    def score(self, users):
        self._net.eval()
        return self._score(np.asarray(users)).cpu().numpy()


def sample_negatives_for(users: np.ndarray, n_items: int, seen: np.ndarray,
                         rng: np.random.Generator) -> np.ndarray:
    """One uniform negative per entry of `users`, resampling items the user has seen.

    `seen` is a dense (n_users, n_items) bool matrix. For ML-1M that is ~22 MB,
    and it is much faster than np.isin against a list of pairs (my first
    version did that and one BPR epoch took almost 3 minutes).
    """
    neg = rng.integers(0, n_items, size=len(users))
    bad = seen[users, neg]
    while bad.any():
        neg[bad] = rng.integers(0, n_items, size=int(bad.sum()))
        bad[bad] = seen[users[bad], neg[bad]]
    return neg
