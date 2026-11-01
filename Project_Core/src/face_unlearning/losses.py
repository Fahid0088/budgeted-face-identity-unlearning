"""Paper Eqs. 5/6 and the separately labeled embedding-preservation adaptation."""

import torch
import torch.nn.functional as F


def dispersion_loss(embeddings, labels, margin=0.2, hard=False, image_ids=None):
    if embeddings.ndim != 2 or labels.ndim != 1 or len(embeddings) != len(labels):
        raise ValueError("Expected embeddings [N,D] and labels [N]")
    with torch.autocast(device_type=embeddings.device.type, enabled=False):
        z = F.normalize(embeddings.float(), dim=1)
        similarities = z @ z.T
    positive = labels[:, None].eq(labels[None, :])
    positive.fill_diagonal_(False)
    if image_ids is not None:
        if len(image_ids) != len(labels):
            raise ValueError("Image ID length mismatch")
        canonical = [str(i) for i in image_ids]
        if any(not i for i in canonical):
            raise ValueError("Empty image ID")
        same_image = labels.new_tensor([[a == b for b in canonical] for a in canonical]).bool()
        if (same_image & ~labels[:, None].eq(labels[None, :])).any():
            raise ValueError("Same image has conflicting labels")
        positive &= ~same_image
    valid = positive.any(dim=1)
    if not valid.any():
        return embeddings.float().sum() * 0.0
    if hard:
        nearest = similarities.masked_fill(~positive, float("-inf")).max(dim=1).values
        return F.relu(margin + nearest[valid]).mean()
    penalties = F.relu(margin + similarities) * positive
    per_anchor = penalties.sum(dim=1) / positive.sum(dim=1).clamp_min(1)
    return per_anchor[valid].mean()


def embedding_preservation_loss(current, original):
    if current.shape != original.shape or current.ndim != 2 or len(current) == 0:
        raise ValueError("Matching non-empty [N,D] embedding arrays are required")
    current = F.normalize(current.float(), dim=1)
    original = F.normalize(original.detach().float(), dim=1)
    return (current - original).square().sum(dim=1).mean()
