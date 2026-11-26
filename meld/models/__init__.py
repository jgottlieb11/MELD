from .base import Base
from .meld_k import MELDK
from .meld_g import MELDG
from .swap import HistorySwap


def build_model(config):
    options = {k: config[k] for k in ("channels", "width", "image_size")}
    name = config["model"]
    if name == "base":
        return Base(**options)
    if name == "meld_k":
        return MELDK(**options, retrieval_dim=config.get("retrieval_dim", 128), top_k=config.get("top_k", 5))
    if name == "meld_g":
        return MELDG(**options, lit_threshold=config.get("lit_threshold", 0.1))
    if name == "swap":
        return HistorySwap(**options, lit_threshold=config.get("lit_threshold", 0.1))
    raise ValueError(name)
