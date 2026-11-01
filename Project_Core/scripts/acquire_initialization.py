"""Acquire the explicit official torchvision ImageNet backbone; never a face checkpoint."""

import json

import requests
import torch

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.paths import CORE, ROOT

URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def main():
    config = {
        "enum": "ResNet18_Weights.IMAGENET1K_V1",
        "url": URL,
        "role": "generic ImageNet object pretraining",
    }
    with Run("phase02_imagenet_acquisition", config, "setup") as run:
        folder = CORE / "artifacts/pretrained"
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "resnet18-f37072fd.pth"
        if not target.exists():
            temporary = target.with_suffix(".pth.partial")
            if temporary.exists():
                raise ValueError(
                    "Partial artifact exists; preserve and inspect instead of overwriting"
                )
            with requests.get(URL, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with temporary.open("xb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if not file_sha256(temporary).startswith("f37072fd"):
                raise ValueError("Artifact hash does not match official filename prefix")
            temporary.rename(target)
        artifact_hash = file_sha256(target)
        if not artifact_hash.startswith("f37072fd"):
            raise ValueError("Existing artifact is not the identified official weight file")
        state = torch.load(target, map_location="cpu", weights_only=True)
        if tuple(state["conv1.weight"].shape) != (64, 3, 7, 7) or tuple(
            state["fc.weight"].shape
        ) != (1000, 512):
            raise ValueError("Unexpected pretrained ResNet18 architecture")
        snapshots = []
        for name, url in {
            "torchvision_resnet18": "https://docs.pytorch.org/vision/0.24/models/generated/torchvision.models.resnet18.html",
            "torch_randomness": "https://docs.pytorch.org/docs/2.9/notes/randomness.html",
            "torch_amp": "https://docs.pytorch.org/docs/2.9/amp.html",
        }.items():
            response = requests.get(url, timeout=45)
            response.raise_for_status()
            path = run.path / (name + ".html")
            path.write_bytes(response.content)
            snapshots.append(
                {
                    "url": url,
                    "status": response.status_code,
                    "snapshot": str(path.relative_to(ROOT)),
                    "sha256": file_sha256(path),
                }
            )
        provenance = {
            **config,
            "artifact": str(target.relative_to(ROOT)),
            "sha256": artifact_hash,
            "bytes": target.stat().st_size,
            "official_prefix_verified": "f37072fd",
            "face_pretrained": False,
            "target_identity_exposure": "unknown incidental ImageNet image exposure; no target-person absence guarantee",
            "source_inference_resolution": 224,
            "local_resolution": 112,
            "preprocessing_source": snapshots[0],
            "source_snapshots": snapshots,
            "acquisition_run": str(run.path.relative_to(ROOT)),
        }
        provenance_path = folder / "resnet18-f37072fd.provenance.json"
        if not provenance_path.exists():
            write_json(provenance_path, provenance)
        else:
            if json.loads(provenance_path.read_text())["sha256"] != artifact_hash:
                raise ValueError("Existing initialization provenance hash differs")
        write_json(run.path / "summary.json", provenance)
        run.metric(0, bytes=target.stat().st_size, sha256=artifact_hash)
        print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
