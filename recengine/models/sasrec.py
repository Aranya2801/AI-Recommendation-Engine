import numpy as np
import torch
from torch import nn

from .torch_base import TorchRecommender


class _Block(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(d, d), nn.Dropout(dropout))

    def forward(self, x, causal, pad):
        # SASRec puts the layer norm on the query only; keys/values are the raw x
        q = self.ln1(x)
        a, _ = self.attn(q, x, x, attn_mask=causal, need_weights=False)
        x = q + a
        x = x + self.ff(self.ln2(x))
        return x * (~pad).unsqueeze(-1)


class _SASRecNet(nn.Module):
    def __init__(self, n_items, d, max_len, blocks, heads, dropout):
        super().__init__()
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)   # 0 = padding
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([_Block(d, heads, dropout) for _ in range(blocks)])
        self.ln = nn.LayerNorm(d)
        self.d = d
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)   # same as the reference implementation
        causal = torch.triu(torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal", causal, persistent=False)

    def encode(self, seq):
        pad = seq == 0
        pos = torch.arange(seq.shape[1], device=seq.device).unsqueeze(0)
        x = self.item(seq) * self.d ** 0.5 + self.pos(pos)
        x = self.drop(x) * (~pad).unsqueeze(-1)
        L = seq.shape[1]
        for blk in self.blocks:
            x = blk(x, self.causal[:L, :L], pad)
        return self.ln(x)


class SASRec(TorchRecommender):
    """Self-attentive sequential recommendation (Kang & McAuley, ICDM 2018).

    Follows the original training recipe: at every position predict the next
    item, BCE against one random negative, sequences cut to the last max_len
    items and left-padded.
    """

    name = "SASRec"

    def __init__(self, d: int = 64, max_len: int = 200, blocks: int = 2, heads: int = 1,
                 dropout: float = 0.2, epochs: int = 200, lr: float = 1e-3,
                 batch_size: int = 128, **kw):
        super().__init__(epochs=epochs, lr=lr, batch_size=batch_size, **kw)
        self.d = d
        self.max_len = max_len
        self.blocks = blocks
        self.heads = heads
        self.dropout = dropout

    def _pad(self, seqs, length):
        out = np.zeros((len(seqs), length), dtype=np.int64)
        for r, s in enumerate(seqs):
            s = s[-length:] + 1          # shift ids by one, 0 is padding
            out[r, length - len(s):] = s
        return out

    def _build(self, split, include_valid):
        self._seqs = split.sequences(include_valid)
        self._n_items = split.n_items
        self._seen = split.matrix(include_valid).toarray().astype(bool)
        # input = seq[:-1], target = seq[1:]
        self._inp = self._pad([s[:-1] for s in self._seqs], self.max_len)
        self._pos = self._pad([s[1:] for s in self._seqs], self.max_len)
        self._full = self._pad(self._seqs, self.max_len)   # used at scoring time
        self._net = _SASRecNet(split.n_items, self.d, self.max_len, self.blocks,
                               self.heads, self.dropout).to(self.device)
        self._opt = torch.optim.Adam(self._net.parameters(), lr=self.lr, betas=(0.9, 0.98))

    def _negatives(self, users, rng):
        shape = self._pos[users].shape
        neg = rng.integers(0, self._n_items, size=shape)
        uu = np.broadcast_to(users[:, None], shape)
        bad = self._seen[uu, neg]
        while bad.any():
            neg[bad] = rng.integers(0, self._n_items, size=int(bad.sum()))
            bad[bad] = self._seen[uu[bad], neg[bad]]
        neg = neg + 1
        neg[self._pos[users] == 0] = 0
        return neg

    def _train_epoch(self, rng):
        n = len(self._seqs)
        perm = rng.permutation(n)
        total, count = 0.0, 0
        for s in range(0, n, self.batch_size):
            users = perm[s:s + self.batch_size]
            inp = torch.from_numpy(self._inp[users]).to(self.device)
            pos = torch.from_numpy(self._pos[users]).to(self.device)
            neg = torch.from_numpy(self._negatives(users, rng)).to(self.device)
            h = self._net.encode(inp)
            pl = (h * self._net.item(pos)).sum(-1)
            nl = (h * self._net.item(neg)).sum(-1)
            mask = pos != 0
            loss = (nn.functional.binary_cross_entropy_with_logits(pl[mask], torch.ones_like(pl[mask]))
                    + nn.functional.binary_cross_entropy_with_logits(nl[mask], torch.zeros_like(nl[mask])))
            self._opt.zero_grad()
            loss.backward()
            self._opt.step()
            total += loss.item()
            count += 1
        return total / count

    def _score(self, users):
        seq = torch.from_numpy(self._full[users]).to(self.device)
        h = self._net.encode(seq)[:, -1, :]
        return h @ self._net.item.weight[1:].T
