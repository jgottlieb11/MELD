from .base import Base
from .image import ImageDepth, ImageSwap
from .meld_k import MELDK
from .meld_g import FUSION_INPUTS, MELDG, MELDGD, MELDGSwap
from .swap import HistorySwap

IMAGE_MODELS = ("unet", "resnet")


def build_model(config):
    options = {k: config[k] for k in ("channels", "width", "image_size")}
    name = config["model"]
    threshold = config.get("lit_threshold", 0.1)
    if name == "base":
        return Base(**options)
    if name == "meld_k":
        return MELDK(**options, retrieval_dim=config.get("retrieval_dim", 128), top_k=config.get("top_k", 5),
                     lit_only=config.get("lit_only", False), dark_only=config.get("dark_only", False),
                     lit_threshold=threshold)
    g_options = {"fusion": config.get("fusion", "gate"), "zero_init": config.get("zero_init", True)}
    if name == "meld_g":
        return MELDG(**options, lit_threshold=threshold, dark_only=config.get("dark_only", False), **g_options)
    if name == "meld_gd":
        return MELDGD(**options, lit_threshold=threshold, dark_only=config.get("dark_only", True),
                      fusion_width=config.get("fusion_width", 16), fusion_layers=config.get("fusion_layers", 2),
                      fusion_bias=config.get("fusion_bias", -5.0),
                      fusion_inputs=tuple(config.get("fusion_inputs", FUSION_INPUTS)), **g_options)
    if name == "meld_g_swap":
        return MELDGSwap(**options, lit_threshold=threshold, dark_only=True, **g_options)
    if name == "swap":
        return HistorySwap(**options, lit_threshold=threshold)
    if name in IMAGE_MODELS:
        return ImageDepth(name, config["image_size"])
    if name.removesuffix("_swap") in IMAGE_MODELS:
        return ImageSwap(name.removesuffix("_swap"), config["image_size"], threshold)
    raise ValueError(name)
