"""Original-model construction and one measured, finite optimizer update."""

import time

import torch
from torch import nn
from torch.nn import functional as F

from .artifacts import file_sha256
from .model import CosFaceHead, FaceEncoder
from .paths import ROOT
from .training_data import batches_per_epoch, load_batch


def build_model(config, initialize=True):
    model_spec = config["model"]
    architecture = model_spec["architecture"]
    if model_spec["objective"] not in {"cosface", "normalized_ce"}:
        raise ValueError("Unsupported objective")
    if architecture == "resnet18":
        model = FaceEncoder(
            model_spec["embedding_dim"], model_spec["classes"], imagenet_weights=False
        )
        expected_kind, unused_prefix = "IMAGENET1K_V1", "fc."
    elif architecture == "inception_resnet_v1":
        from .face_backbones import FacePretrainedEncoder

        model = FacePretrainedEncoder(
            model_spec["embedding_dim"], model_spec["classes"], model_spec["dropout"]
        )
        expected_kind, unused_prefix = "VGGFACE2_FACENET", "logits."
    else:
        raise ValueError("Unsupported architecture; no silent substitutions")
    if initialize:
        spec = config["initialization"]
        if spec["kind"] != expected_kind:
            raise ValueError("Initialization does not match architecture")
        path = ROOT / spec["artifact"]
        if not path.is_file() or file_sha256(path) != spec["sha256"]:
            raise ValueError(
                "Missing/unverified initialization artifact; never substitute random weights"
            )
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = {k: v for k, v in state.items() if not k.startswith(unused_prefix)}
        model.backbone.load_state_dict(state, strict=True)
    margin = model_spec["margin"] if model_spec["objective"] == "cosface" else 0.0
    model.classifier = CosFaceHead(
        model_spec["embedding_dim"], model_spec["classes"], model_spec["scale"], margin
    )
    return model


def configure_optimizer(model, config, size):
    spec = config["training"]
    if spec["optimizer"] != "sgd" or spec["scheduler"] != "linear_after_warmup":
        raise ValueError("Unsupported optimizer/scheduler")
    optimizer = torch.optim.SGD(
        [
            {"params": model.backbone.parameters(), "lr": spec["backbone_lr"]},
            {
                "params": [*model.projection.parameters(), *model.classifier.parameters()],
                "lr": spec["head_lr"],
            },
        ],
        momentum=spec["momentum"],
        weight_decay=spec["weight_decay"],
    )
    per_epoch = batches_per_epoch(size, spec["batch_size"])
    total, warmup = spec["epochs"] * per_epoch, spec["warmup_epochs"] * per_epoch

    def factor(step):
        if warmup and step < warmup:
            return (step + 1) / warmup
        return max(0.0, (total - step) / max(1, total - warmup))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    scaler = torch.amp.GradScaler(
        config["device"],
        enabled=spec["amp"] and config["device"] == "cuda",
        init_scale=spec["amp_initial_scale"],
    )
    return optimizer, scheduler, scaler


def synchronize(device):
    if device == "cuda":
        torch.cuda.synchronize()


def train_step(model, optimizer, scheduler, scaler, dataset, indices, config):
    device, spec = config["device"], config["training"]
    synchronize(device)
    start = time.perf_counter()
    images, labels, image_ids = load_batch(dataset, indices, device)
    synchronize(device)
    data_seconds = time.perf_counter() - start
    model.train()
    bn_policy = spec.get("batchnorm_policy", "train")
    if bn_policy not in {"train", "eval"}:
        raise ValueError("Unknown BN policy")
    if bn_policy == "eval":
        for module in model.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
    optimizer.zero_grad(set_to_none=True)
    learning_rates = [group["lr"] for group in optimizer.param_groups]
    synchronize(device)
    started = time.perf_counter()
    with torch.autocast(device_type=device, dtype=torch.float16, enabled=scaler.is_enabled()):
        embeddings = model(images)
        margin_labels = labels if config["model"]["objective"] == "cosface" else None
        logits = model.classifier(embeddings, margin_labels)
        loss = F.cross_entropy(logits, labels)
        inference_logits = model.classifier(embeddings.detach(), None)
        correct = int((inference_logits.argmax(1) == labels).sum())
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss; update not counted")
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    norm = nn.utils.clip_grad_norm_(
        model.parameters(), spec["gradient_clip_norm"], error_if_nonfinite=True
    )
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    if scaler.get_scale() < scale_before:
        raise FloatingPointError("AMP skipped an update; do not silently count it as learning")
    scheduler.step()
    synchronize(device)
    seconds = time.perf_counter() - started
    return {
        "loss": float(loss.detach()),
        "accuracy": correct / len(labels),
        "correct": correct,
        "images": len(labels),
        "data_seconds": data_seconds,
        "update_seconds": seconds,
        "images_per_second": len(labels) / (seconds + data_seconds),
        "gradient_norm": float(norm),
        "amp_scale": scaler.get_scale(),
        "skipped_updates": 0,
        "backbone_lr": learning_rates[0],
        "head_lr": learning_rates[1],
        "peak_allocated_bytes": torch.cuda.max_memory_allocated() if device == "cuda" else 0,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved() if device == "cuda" else 0,
        "image_ids": image_ids,
    }
