import json

import safetensors
import torch
from safetensors.torch import save_file

from ltx_core.loader.sft_loader import SafetensorsModelStateDictLoader


def test_metadata_reads_config_from_header_without_safe_open(tmp_path, monkeypatch):
    checkpoint_path = tmp_path / "model.safetensors"
    save_file(
        {"weight": torch.zeros(1)},
        str(checkpoint_path),
        metadata={"config": json.dumps({"hidden_size": 128, "name": "demo"})},
    )

    def fail_safe_open(*args, **kwargs):
        raise AssertionError("metadata() should not call safetensors.safe_open")

    monkeypatch.setattr(safetensors, "safe_open", fail_safe_open)

    loader = SafetensorsModelStateDictLoader()
    assert loader.metadata(str(checkpoint_path)) == {"hidden_size": 128, "name": "demo"}


def test_metadata_returns_empty_dict_when_config_is_missing(tmp_path):
    checkpoint_path = tmp_path / "model.safetensors"
    save_file({"weight": torch.zeros(1)}, str(checkpoint_path), metadata={"other": "value"})

    loader = SafetensorsModelStateDictLoader()
    assert loader.metadata(str(checkpoint_path)) == {}
