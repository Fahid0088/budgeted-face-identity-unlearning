"""Identified MIT PyTorch port + maintainer-release VGGFace2 artifact; no pip changes."""

import json

import requests
import torch

from face_unlearning.artifacts import Run, file_sha256, write_json
from face_unlearning.paths import CORE, ROOT

COMMIT = "787da06156087cd6b616fe6608213722bddc30cd"
BASE = "https://raw.githubusercontent.com/timesler/facenet-pytorch/" + COMMIT
WEIGHTS = "https://github.com/timesler/facenet-pytorch/releases/download/v2.2.9/20180402-114759-vggface2.pt"


def main():
    config = {"role": "face-pretrained alternative after both ImageNet pilots failed frozen gate",
              "architecture": "inception_resnet_v1", "commit": COMMIT, "artifact_url": WEIGHTS,
              "author_unlearning_checkpoint": False, "pip_install": False}
    with Run("phase02_vggface2_acquisition", config, "setup") as run:
        sources = {}
        for name, suffix in {"architecture": "/models/inception_resnet_v1.py", "license": "/LICENSE.md", "readme": "/README.md"}.items():
            response = requests.get(BASE + suffix, timeout=45)
            response.raise_for_status()
            path = run.path / (name + ".txt")
            path.write_bytes(response.content)
            sources[name] = {"url": BASE + suffix, "sha256": file_sha256(path), "snapshot": str(path.relative_to(ROOT))}
        vendor = CORE / "src/face_unlearning/vendor"
        vendor.mkdir(parents=True, exist_ok=True)
        source = (run.path / "architecture.txt").read_text()
        source = source[:source.index("def load_weights(")]
        for line in ["import os\n", "import requests\n", "from requests.adapters import HTTPAdapter\n", "from .utils.download import download_url_to_file\n"]:
            source = source.replace(line, "")
        source = "# MIT copyright2019 Timothy Esler; see LICENSE.facenet-pytorch.md.\n# Upstream commit " + COMMIT + "; only downloader/imports removed.\n" + source
        source += '\ndef load_weights(*args, **kwargs):\n    raise RuntimeError("Use the project verified local artifact loader; implicit downloads disabled")\n'
        target_source = vendor / "inception_resnet_v1.py"
        if target_source.exists() and target_source.read_text(encoding="utf-8") != source:
            raise ValueError("Vendored architecture differs; preserve existing source")
        if not target_source.exists():
            target_source.write_text(source, encoding="utf-8")
            (vendor / "__init__.py").write_text('"""Licensed pinned backbone code; no implicit downloads."""\n', encoding="utf-8")
            (vendor / "LICENSE.facenet-pytorch.md").write_bytes((run.path / "license.txt").read_bytes())
        target = CORE / "artifacts/pretrained/20180402-114759-vggface2.pt"
        if not target.exists():
            temporary = target.with_suffix(".pt.partial")
            if temporary.exists():
                raise ValueError("Partial artifact exists; preserve and inspect")
            with requests.get(WEIGHTS, stream=True, timeout=(15, 90)) as response:
                response.raise_for_status()
                with temporary.open("xb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            torch.load(temporary, map_location="cpu", weights_only=True)
            temporary.rename(target)
        state = torch.load(target, map_location="cpu", weights_only=True)
        if tuple(state["last_linear.weight"].shape) != (512, 1792) or tuple(state["logits.weight"].shape) != (8631, 512):
            raise ValueError("Unexpected face checkpoint architecture/classes")
        provenance = {**config, "kind": "VGGFACE2_FACENET", "artifact": str(target.relative_to(ROOT)),
                      "sha256": file_sha256(target), "bytes": target.stat().st_size,
                      "face_pretrained": True, "pretraining_identities": 8631,
                      "target_identity_exposure": "CelebA/VGGFace2 target-person overlap unknown and plausible; no unseen-person or certified pretraining-removal claim",
                      "embedding_dim_native": 512, "source_image_size": 160,
                      "source_standardization": "(RGB_pixel - 127.5) / 128",
                      "original_face_alignment": "MTCNN recommended upstream; local CelebA aligned crop with deterministic center-square is an explicit adaptation",
                      "source_files": sources, "vendored_sha256": file_sha256(target_source),
                      "modifications": "Only unused downloader imports and load_weights/get_torch_home removed; implicit downloads raise. Architecture tensor operations unchanged.",
                      "comparison_limit": "Architecture and preprocessing differ from ResNet18 ImageNet pilots; not a controlled pretraining-only comparison",
                      "acquisition_run": str(run.path.relative_to(ROOT))}
        artifact_provenance = target.with_suffix(".provenance.json")
        if not artifact_provenance.exists():
            write_json(artifact_provenance, provenance)
        write_json(run.path / "summary.json", provenance)
        run.metric(0, artifact_sha256=provenance["sha256"], bytes=target.stat().st_size)
        print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
