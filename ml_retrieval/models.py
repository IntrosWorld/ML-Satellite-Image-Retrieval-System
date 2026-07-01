from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int, embed_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.GELU(),
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, embed_dim),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.net(features), dim=-1)


def build_backbone(name: str = "resnet18", pretrained: bool = True):
    """Build a feature backbone.

    Uses timm when available so Swin V2 can be selected with a name such as
    `swinv2_tiny_window8_256`. Falls back to torchvision ResNet18.
    """

    try:
      import timm

      model = timm.create_model(name, pretrained=pretrained, num_classes=0, global_pool="avg")
      return model, int(model.num_features)
    except Exception:
      from torchvision.models import ResNet18_Weights, resnet18

      weights = ResNet18_Weights.DEFAULT if pretrained else None
      model = resnet18(weights=weights)
      in_dim = model.fc.in_features
      model.fc = nn.Identity()
      return model, in_dim


class MultiModalRetrievalModel(nn.Module):
    """Modality-specific encoders with a shared projection head."""

    def __init__(
        self,
        modalities: tuple[str, ...] = ("Optical", "SAR", "Multispectral"),
        backbone_name: str = "resnet18",
        embed_dim: int = 512,
        pretrained: bool = True,
        num_labels: int = 8,
    ):
        super().__init__()
        self.modalities = modalities
        encoders = {}
        feature_dim = None
        for modality in modalities:
            encoder, dim = build_backbone(backbone_name, pretrained=pretrained)
            encoders[modality] = encoder
            feature_dim = dim
        if feature_dim is None:
            raise ValueError("At least one modality is required")
        self.encoders = nn.ModuleDict(encoders)
        self.projection = ProjectionHead(feature_dim, embed_dim)
        self.label_head = nn.Linear(feature_dim, num_labels)

    def forward(self, images: torch.Tensor, modality: str):
        if modality not in self.encoders:
            raise KeyError(f"Unknown modality: {modality}")
        features = self.encoders[modality](images)
        embedding = self.projection(features)
        label_logits = self.label_head(features)
        return {"embedding": embedding, "label_logits": label_logits}


def supervised_contrastive_loss(embeddings: torch.Tensor, scene_ids: list[str], temperature: float = 0.07):
    """Simple scene-id contrastive loss for paired SAR/Optical/Multispectral samples."""

    similarity = embeddings @ embeddings.T / temperature
    device = embeddings.device
    labels = torch.tensor([[a == b for b in scene_ids] for a in scene_ids], device=device, dtype=torch.bool)
    labels.fill_diagonal_(False)
    logits_mask = ~torch.eye(len(scene_ids), device=device, dtype=torch.bool)
    exp_logits = torch.exp(similarity) * logits_mask
    log_prob = similarity - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-8))
    positives = labels.sum(dim=1).clamp_min(1)
    loss = -(log_prob * labels).sum(dim=1) / positives
    return loss.mean()

