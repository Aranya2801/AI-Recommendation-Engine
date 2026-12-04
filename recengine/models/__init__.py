from .base import Recommender
from .ease import EASE
from .ials import IALS
from .itemknn import ItemKNN
from .pop import MostPopular

MODELS = {
    "Pop": MostPopular,
    "ItemKNN": ItemKNN,
    "EASE": EASE,
    "iALS": IALS,
}

__all__ = ["Recommender", "MODELS", "MostPopular", "ItemKNN", "EASE", "IALS"]
