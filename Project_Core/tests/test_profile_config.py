from copy import deepcopy

import pytest
import yaml

from face_unlearning.paths import CORE
from face_unlearning.profile_gpu import validate_config


def test_profile_config_is_explicitly_synthetic_and_random():
    config = yaml.safe_load((CORE / "configs/phase0_profile.yaml").read_text(encoding="utf-8"))
    assert validate_config(config)["research_result"] is False
    assert config["model"]["initialization"] == "random_for_profile_only"


@pytest.mark.parametrize(
    "field,value", [("research_result", True), ("batch_sizes", [1, 3]), ("measured_steps", 1)]
)
def test_invalid_profile_rejected(field, value):
    config = yaml.safe_load((CORE / "configs/phase0_profile.yaml").read_text(encoding="utf-8"))
    config = deepcopy(config)
    if field == "research_result":
        config[field] = value
    else:
        config["runtime"][field] = value
    with pytest.raises(ValueError):
        validate_config(config)
