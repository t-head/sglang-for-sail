from types import SimpleNamespace

import pytest

from sglang.srt.utils import common


@pytest.fixture
def device(monkeypatch):
    prop = SimpleNamespace(name="ZW-Unknown", uuid="aabb")
    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(common.torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        common.torch.cuda, "get_device_properties", {1: prop}.__getitem__
    )
    return prop


@pytest.mark.parametrize(
    ("name", "supported"),
    [
        ("ZW-M890P", True),
        ("ZW-M890P2", True),
        ("ZW-M810E", False),
        ("NVIDIA L20", False),
    ],
)
def test_runtime_model(device, name, supported):
    device.name = name
    assert common.is_sail_m890p_family() is supported


def test_unknown_runtime_name_matches_current_uuid(device, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "Path", lambda _: tmp_path)
    for slot, model, uuid in (("00", "ZW-M890P2", "AABB"), ("01", "ZW-M810E", "CCDD")):
        card = tmp_path / slot
        card.mkdir()
        (card / "information").write_text(f"Model:\t{model}\nPPU UUID:\tGPU-{uuid}\n")

    assert common.is_sail_m890p_family()
    device.uuid = "ccdd"
    assert not common.is_sail_m890p_family()
    device.uuid = "eeff"
    assert not common.is_sail_m890p_family()


def test_unknown_without_driver_info(device, tmp_path, monkeypatch):
    monkeypatch.setattr(common, "Path", lambda _: tmp_path)
    assert not common.is_sail_m890p_family()
    del device.uuid
    assert not common.is_sail_m890p_family()


def test_no_cuda(monkeypatch):
    monkeypatch.setattr(common.torch.cuda, "is_available", lambda: False)
    assert not common.is_sail_m890p_family()
