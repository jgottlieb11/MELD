import math

import torch
from torch import nn
from torch.nn import functional as F

from .base import DepthHead


class MELDK(nn.Module):
    def __init__(self, channels=768, width=256, image_size=384, retrieval_dim=128, top_k=5):
        super().__init__()
        self.head = DepthHead(channels, width, image_size)
        self.query = nn.Linear(channels, retrieval_dim)
        self.key = nn.Linear(channels, retrieval_dim)
        self.value = nn.Linear(channels, retrieval_dim)
        self.project = nn.Linear(retrieval_dim, channels)
        self.gate = nn.Linear(2 * channels, channels)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.top_k = top_k
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def retrieve(self, features):
        current = features[:, -1]
        past = features[:, :-1].flatten(1, 2)
        q = F.normalize(self.query(current), dim=-1)
        k = F.normalize(self.key(past), dim=-1)
        scores = torch.bmm(q, k.transpose(1, 2)) * self.log_scale.exp()
        selected, indices = scores.topk(min(self.top_k, scores.shape[-1]), dim=-1)
        values = self.value(past)
        batch = torch.arange(features.shape[0], device=features.device)[:, None, None]
        weights = selected.softmax(dim=-1)
        retrieved = (values[batch, indices] * weights.unsqueeze(-1)).sum(dim=2)
        return self.project(retrieved), indices

    def forward(self, features, **kwargs):
        current = features[:, -1]
        if features.shape[1] < 2:
            return self.head(current)
        retrieved, _ = self.retrieve(features)
        gate = torch.sigmoid(self.gate(torch.cat([current, retrieved], dim=-1)))
        return self.head(current + gate * retrieved)
