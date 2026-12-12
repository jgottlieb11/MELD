import torch

CHECKPOINT = "apiantonio/vjepa2.1-vit-base-384"
REVISION = "ea7765861aa689985c593727725afa378fc87492"
DINOV2 = "facebook/dinov2-base"
DINOV2_SIZE = 336
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_encoder(device="cuda", checkpoint=CHECKPOINT, revision=REVISION):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(checkpoint, revision=revision, trust_remote_code=True, dtype=torch.float32)
    model.eval().requires_grad_(False)
    return model.to(device)


def preprocess(rgb):
    mean = rgb.new_tensor(MEAN)[:, None, None]
    std = rgb.new_tensor(STD)[:, None, None]
    return (rgb - mean) / std


@torch.no_grad()
def encode(model, rgb):
    pixels = preprocess(rgb)[:, :, None]
    output = model(pixel_values_videos=pixels, skip_predictor=True)
    return output.last_hidden_state


def load_dinov2(device="cuda"):
    from transformers import AutoModel

    model = AutoModel.from_pretrained(DINOV2, dtype=torch.float32)
    model.eval().requires_grad_(False)
    return model.to(device)


@torch.no_grad()
def encode_dinov2(model, rgb):
    return model(pixel_values=preprocess(rgb)).last_hidden_state[:, 1:]
