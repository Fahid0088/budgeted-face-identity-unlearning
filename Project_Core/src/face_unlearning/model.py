"""Small-model adaptation; not the IResNet-50 architecture from the base paper."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18


class FaceEncoder(nn.Module):
    def __init__(self, embedding_dim=128, classes=100, imagenet_weights=False):
        super().__init__()
        self.backbone = resnet18(weights=ResNet18_Weights.DEFAULT if imagenet_weights else None)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.projection = nn.Linear(features, embedding_dim, bias=False)
        self.classifier = nn.Linear(embedding_dim, classes, bias=False)

    def forward(self, images):
        return F.normalize(self.projection(self.backbone(images)).float(), dim=1)

    def logits(self, embeddings, scale=1.0):
        return scale * self.classifier(embeddings)

    def freeze_classifier(self):
        for parameter in self.classifier.parameters():
            parameter.requires_grad_(False)


class CosFaceHead(nn.Module):
    """Use labels only in the TRAINING margin path; inference never needs labels."""

    def __init__(self, embedding_dim, classes, scale=64.0, margin=0.4):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale, self.margin = scale, margin

    def forward(self, embeddings, labels=None):
        cosine = F.linear(
            F.normalize(embeddings.float(), dim=1), F.normalize(self.weight.float(), dim=1)
        )
        if labels is not None:
            cosine = cosine - self.margin * F.one_hot(labels, self.weight.shape[0])
        return self.scale * cosine
