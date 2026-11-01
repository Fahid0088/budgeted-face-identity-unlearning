"""Full CPU checkpoints, RNG states and strict protocol-checked resume."""

import copy
import random
from pathlib import Path

import numpy as np
import torch

from .artifacts import file_sha256
from .data_protocol import digest, json_bytes


def config_hash(config):
    return digest(json_bytes(config))


def cpu_tree(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    return copy.deepcopy(value)


def capture_rng():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        if not torch.cuda.is_available():
            raise ValueError("CUDA RNG checkpoint cannot resume without CUDA")
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(
    path, model, optimizer, scheduler, scaler, progress, config, split_hash, initialization
):
    path = Path(path)
    if path.exists():
        raise FileExistsError("Checkpoints are immutable; never overwrite")
    payload = {
        "format_version": 1,
        "model": cpu_tree(model.state_dict()),
        "optimizer": cpu_tree(optimizer.state_dict()),
        "scheduler": cpu_tree(scheduler.state_dict()),
        "scaler": cpu_tree(scaler.state_dict()),
        "rng": capture_rng(),
        "progress": cpu_tree(progress),
        "config": config,
        "config_sha256": config_hash(config),
        "split_sha256": split_hash,
        "initialization": initialization,
        "sampler": {
            "epoch": progress["epoch"],
            "cursor": progress["cursor"],
            "seed": config["seed"],
        },
    }
    with path.open("xb") as stream:
        torch.save(payload, stream)
    return file_sha256(path)


def load_checkpoint(path, model, optimizer, scheduler, scaler, config, split_hash, device):
    # Only trusted, locally generated project checkpoints are loaded with weights_only=False.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if (
        checkpoint["config_sha256"] != config_hash(config)
        or checkpoint["split_sha256"] != split_hash
    ):
        raise ValueError("Resume config/split differs; start a separately labeled run")
    if checkpoint["config_sha256"] != config_hash(checkpoint["config"]):
        raise ValueError("Checkpoint config content hash mismatch")
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(device)
    optimizer.load_state_dict(checkpoint["optimizer"])
    for state in optimizer.state.values():
        for key, value in state.items():
            if isinstance(value, torch.Tensor):
                state[key] = value.to(device)
    scheduler.load_state_dict(checkpoint["scheduler"])
    scaler.load_state_dict(checkpoint["scaler"])
    progress = checkpoint["progress"]
    if checkpoint["sampler"] != {
        "epoch": progress["epoch"],
        "cursor": progress["cursor"],
        "seed": config["seed"],
    }:
        raise ValueError("Checkpoint sampler/progress disagree")
    restore_rng(checkpoint["rng"])
    return progress, checkpoint["initialization"]
