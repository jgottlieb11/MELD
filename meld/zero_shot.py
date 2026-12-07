import torch
from torch import nn
from torch.nn import functional as F

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def fill(depth):
    out = []
    for image in depth:
        good = torch.isfinite(image) & (image > 0)
        value = image[good].median() if good.any() else torch.tensor(1.0, device=image.device)
        out.append(torch.where(good, image, value))
    return torch.stack(out)


def resize(image, size):
    return F.interpolate(image, size=(size, size), mode="bilinear", align_corners=False)


class DepthAnything(nn.Module):
    def __init__(self, name="depth-anything/Depth-Anything-V2-Metric-Outdoor-Large-hf", image_size=384, input_size=518):
        super().__init__()
        from transformers import AutoModelForDepthEstimation

        self.model = AutoModelForDepthEstimation.from_pretrained(name)
        self.image_size, self.input_size = image_size, input_size

    def forward(self, features=None, poses=None, intrinsics=None, rgb=None):
        image = resize(rgb[:, -1], self.input_size)
        image = (image - MEAN.to(image)) / STD.to(image)
        depth = self.model(pixel_values=image).predicted_depth
        return fill(resize(depth[:, None], self.image_size)[:, 0].float())


class MoGe(nn.Module):
    def __init__(self, name="Ruicheng/moge-2-vitl-normal", image_size=384):
        super().__init__()
        from moge.model.v2 import MoGeModel

        self.model = MoGeModel.from_pretrained(name)
        self.image_size = image_size

    def forward(self, features=None, poses=None, intrinsics=None, rgb=None):
        depth = self.model.infer(rgb[:, -1], use_fp16=rgb.is_cuda)["depth"]
        return fill(resize(depth[:, None].float(), self.image_size)[:, 0])


class VGGTDepth(nn.Module):
    def __init__(self, name="facebook/VGGT-1B", image_size=384, input_size=518):
        super().__init__()
        from vggt.models.vggt import VGGT

        self.model = VGGT.from_pretrained(name)
        self.image_size, self.input_size = image_size, input_size

    def forward(self, features=None, poses=None, intrinsics=None, rgb=None):
        batch, length = rgb.shape[:2]
        images = resize(rgb.flatten(0, 1), self.input_size).reshape(batch, length, 3, self.input_size, self.input_size)
        dtype = torch.bfloat16 if rgb.is_cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.autocast(device_type=rgb.device.type, dtype=dtype, enabled=rgb.is_cuda):
            depth = self.model(images)["depth"][:, -1, ..., 0]
        return fill(resize(depth[:, None].float(), self.image_size)[:, 0])


ZERO_SHOT = {"depth_anything": DepthAnything, "moge": MoGe, "vggt": VGGTDepth}
