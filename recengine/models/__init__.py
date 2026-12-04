from .base import Recommender
from .bpr import BPRMF
from .ease import EASE
from .ials import IALS
from .itemknn import ItemKNN
from .markov import ItemMarkov
from .neumf import NeuMF
from .pop import MostPopular
from .sasrec import SASRec

MODELS = {
    "Pop": MostPopular,
    "ItemKNN": ItemKNN,
    "EASE": EASE,
    "iALS": IALS,
    "BPR-MF": BPRMF,
    "NeuMF": NeuMF,
    "Markov": ItemMarkov,
    "SASRec": SASRec,
}

__all__ = ["Recommender", "MODELS", "MostPopular", "ItemKNN", "EASE", "IALS",
           "BPRMF", "NeuMF", "ItemMarkov", "SASRec"]
