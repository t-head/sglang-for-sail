import base64
import io
import os
import shlex
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import pytest
import requests
import torch
from PIL import Image


@contextmanager
def diffusion_server(spec, extra=()):
    from sglang.multimodal_gen.test.server.test_server_utils import ServerManager
    from sglang.test.test_utils import find_available_port

    port = find_available_port(28800)
    server = ServerManager(
        spec["model"],
        port,
        wait_deadline=spec.get("timeout", 1200),
        extra_args=shlex.join([*spec.get("args", []), *extra]),
    )
    ctx = server.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        ctx.cleanup()


@pytest.mark.parametrize("mode", ["t2v", "i2v"])
def test_M16_hunyuanvideo15(mode, recipes, tmp_path):
    spec = recipes("M16")[mode]
    cv2 = pytest.importorskip(
        "cv2", reason="video validation needs an OpenCV build with FFmpeg"
    )
    from openai import OpenAI

    with diffusion_server(spec) as url, ExitStack() as files:
        client = OpenAI(base_url=url + "/v1", api_key="test", timeout=180)
        kwargs = {
            "model": spec["model"],
            "prompt": spec["prompt"],
            "size": spec["size"],
            "seconds": spec["seconds"],
            "extra_body": {"seed": spec["seed"], "fps": spec["fps"]},
        }
        if mode == "i2v":
            kwargs["input_reference"] = files.enter_context(
                open(spec["input_image"], "rb")
            )
        job = client.videos.create(**kwargs)
        deadline = time.monotonic() + spec.get("timeout", 1200)
        while job.status != "completed":
            assert job.status not in ("failed", "cancelled"), str(job.error)
            assert time.monotonic() < deadline, job.status
            time.sleep(1)
            job = client.videos.retrieve(job.id)
        target = tmp_path / "output.mp4"
        target.write_bytes(client.videos.download_content(video_id=job.id).read())
    cap = cv2.VideoCapture(str(target))
    try:
        assert cap.isOpened() and abs(cap.get(cv2.CAP_PROP_FPS) - spec["fps"]) < 0.1
        width, height = map(int, spec["size"].split("x"))
        assert spec["reference_frames"] and 0 <= spec["max_mae"] < 255
        n = 0
        checked = set()
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            assert bgr.shape == (height, width, 3)
            if str(n) in spec["reference_frames"]:
                ref = np.array(
                    Image.open(spec["reference_frames"][str(n)]).convert("RGB")
                )
                assert ref.shape == bgr.shape
                assert (
                    np.abs(ref.astype(float) - bgr[:, :, ::-1]).mean()
                    <= spec["max_mae"]
                )
                checked.add(str(n))
            n += 1
        assert n == spec["num_frames"] and checked == set(spec["reference_frames"])
    finally:
        cap.release()


def _parallel_forward(rank, rendezvous):
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = "2"
    from sglang.multimodal_gen.runtime.distributed import parallel_state as dist
    from sglang.multimodal_gen.runtime.distributed.pipeline_parallel import (
        prune_pipeline_stage,
    )
    from sglang.multimodal_gen.test.unit.test_pipeline_parallel import _Toy

    torch.cuda.set_device(rank)
    torch.manual_seed(12)
    model = _Toy().to(rank).eval()
    data = torch.arange(48, dtype=torch.float32, device=rank).reshape(2, 6, 4) / 48
    with torch.inference_mode():
        expected = model(data)
        dist.init_distributed_environment(
            world_size=2,
            rank=rank,
            local_rank=rank,
            distributed_init_method=rendezvous,
            timeout=120,
        )
        try:
            dist.initialize_model_parallel(
                pipeline_parallel_degree=2, sequence_parallel_degree=1
            )
            prune_pipeline_stage(model)
            assert 0 < len(model._pp_owned) < len(model.blocks)
            torch.testing.assert_close(model(data), expected, rtol=0, atol=0)
        finally:
            dist.destroy_model_parallel()
            dist.destroy_distributed_environment()


def test_F25_dit_two_rank_transfer(tmp_path):
    if torch.cuda.device_count() < 2:
        pytest.skip("requires a pair of PPUs")
    torch.multiprocessing.spawn(
        _parallel_forward, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2
    )


def _image(url, spec, adapter=None):
    payload = {**spec["request"], "model": spec["model"], "response_format": "b64_json"}
    assert "seed" in payload and "lora" not in payload
    if adapter is not None:
        payload["lora"] = {"path": adapter}
    r = requests.post(
        url + "/v1/images/generations", json=payload, timeout=spec.get("timeout", 1200)
    )
    r.raise_for_status()
    image = Image.open(io.BytesIO(base64.b64decode(r.json()["data"][0]["b64_json"])))
    return np.asarray(image.convert("RGB"), dtype=np.float32)


def test_F25_request_lora_switch(recipes):
    spec = recipes("F25")
    adapters = spec["adapters"]
    assert len(adapters) == 2 and len(set(adapters)) == 2
    keys = [*adapters, None]
    reference = {}
    for adapter in keys:
        with diffusion_server(spec, ["--lora-path", adapter] if adapter else []) as url:
            reference[adapter] = _image(url, spec)
    tolerance = spec["max_mae"]
    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            assert np.abs(reference[a] - reference[b]).mean() > tolerance
    with diffusion_server(spec) as url:
        for adapter in [*keys, keys[0]]:
            image = _image(url, spec, adapter)
            assert image.shape == reference[adapter].shape
            assert np.abs(image - reference[adapter]).mean() <= tolerance
