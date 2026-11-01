"""Identified face-pretrained alternative. Not the paper's IResNet checkpoint."""

from torch import nn
from torch.nn import functional as F

from .vendor.inception_resnet_v1 import InceptionResnetV1


class FacePretrainedEncoder(nn.Module):
    def __init__(self, embedding_dim=512, classes=100, dropout=0.1):
        super().__init__()
        self.backbone = InceptionResnetV1(pretrained=None, classify=False, dropout_prob=dropout)
        self.projection = (
            nn.Identity() if embedding_dim == 512 else nn.Linear(512, embedding_dim, bias=False)
        )
        self.classifier = nn.Linear(embedding_dim, classes, bias=False)

    def forward(self, images):
        return F.normalize(self.projection(self.backbone(images)).float(), dim=1)

    def logits(self, embeddings, scale=1.0):
        return scale * self.classifier(embeddings)

    def freeze_classifier(self):
        for parameter in self.classifier.parameters():
            parameter.requires_grad_(False)
