from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from sglang.srt.entrypoints.openai.protocol import ChatCompletionMessageContentVideoURL
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors import glm4v as glm4v_module
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.multimodal.processors.glm4v import (
    Glm4vImageProcessor,
    _merge_glm_video_configs,
    _pre_resize_frames_for_processor,
    glm_decode_frames_at,
    glm_processor_video_config,
    glm_sample_and_decode_sync,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _processor():
    processor = Glm4vImageProcessor.__new__(Glm4vImageProcessor)
    processor.IM_TOKEN_ID = 99
    processor.VIDEO_START_TOKEN_ID = 101
    processor.VIDEO_END_TOKEN_ID = 102
    return processor


def test_glm4v_partitions_shared_image_and_video_token_offsets():
    processor = _processor()
    mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    input_ids = torch.tensor(
        [
            1,
            99,
            99,  # image 1
            2,
            99,
            99,
            99,  # image 2
            3,
            101,  # begin video
            4,
            99,
            99,  # frame 1
            5,
            99,
            99,
            99,  # frame 2
            6,
            102,  # end video
            7,
        ]
    )

    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE) == [
        (1, 2),
        (4, 6),
    ]
    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.VIDEO) == [
        (10, 11),
        (13, 15),
    ]


def test_glm4v_keeps_interleaved_media_offsets_in_their_modalities():
    processor = _processor()
    mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=99)
    input_ids = torch.tensor(
        [
            101,
            99,
            99,
            102,  # video 1
            8,
            99,  # image
            9,
            101,
            99,
            10,
            99,
            102,  # video 2
        ]
    )

    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE) == [
        (5, 5)
    ]
    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.VIDEO) == [
        (1, 2),
        (8, 8),
        (10, 10),
    ]


def test_glm4v_uses_default_offsets_when_token_ids_are_distinct():
    processor = _processor()
    mm_tokens = MultimodalSpecialTokens(image_token_id=99, video_token_id=100)
    input_ids = torch.tensor([99, 99, 1, 100, 100])

    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.IMAGE) == [
        (0, 1)
    ]
    assert processor.get_mm_item_offsets(input_ids, mm_tokens, Modality.VIDEO) == [
        (3, 4)
    ]


def test_glm4v_encoder_disaggregated_prompt_keeps_image_grid_positions():
    """A language-only server rebuilds the prompt from the encoder's embeddings
    and grids; its image tokens used to get plain text positions because the
    grids never reached the M-RoPE computation."""
    processor = _processor()
    processor.IM_START_TOKEN_ID = 97
    processor.IM_END_TOKEN_ID = 96
    processor.hf_config = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )

    # One image whose 4 x 6 patch grid merges into 2 x 3 tokens.
    output = processor.get_mm_data(
        [5, 97, 99, 96, 7],
        {Modality.IMAGE: torch.zeros(6, 8)},
        img_grid_thw=torch.tensor([[1, 4, 6]]),
    )

    assert output.input_ids == [5, 97] + [99] * 6 + [96, 7]
    expected = torch.tensor(
        [
            [0, 1, 2, 2, 2, 2, 2, 2, 5, 6],
            [0, 1, 2, 2, 2, 3, 3, 3, 5, 6],
            [0, 1, 2, 3, 4, 2, 3, 4, 5, 6],
        ]
    )
    assert torch.equal(output.mrope_positions, expected)
    assert output.mrope_position_delta.item() == 7 - 10


@pytest.mark.parametrize(
    "media, grid_format",
    [
        ((), "tensor"),
        (("wide",), "tensor"),
        (("wide", "tall"), "tensor"),
        (("tall", "wide"), "tensor"),
        (("wide", "video_wide", "tall", "video_tall"), "tensor"),
        (("square",), "tensor"),
        (("wide",), "list"),
        (("wide",), "numpy"),
        (("square", "video_wide", "tall", "video_tall"), "list"),
        (("square", "video_wide", "tall", "video_tall"), "numpy"),
        (("square", "video_wide", "tall", "video_tall"), "mixed"),
    ],
)
def test_glm4v_split_items_rebuild_precomputed_mrope(media, grid_format):
    processor = _processor()
    processor.hf_config = SimpleNamespace(
        image_token_id=99,
        video_start_token_id=101,
        video_end_token_id=102,
        vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    grids = {
        "wide": torch.tensor([[1, 2, 6]], dtype=torch.int32),
        "tall": torch.tensor([[1, 4, 2]], dtype=torch.int32),
        "square": torch.tensor([[1, 4, 4]], dtype=torch.int32),
        "video_wide": torch.tensor([[2, 2, 4]], dtype=torch.int32),
        "video_tall": torch.tensor([[1, 4, 2]], dtype=torch.int32),
    }
    ids, items = [5], []
    images, videos = [], []
    for index, name in enumerate(media):
        grid = grids[name]
        t, h, w = grid[0].tolist()
        if name.startswith("video"):
            videos.append(grid)
            ids += [101] + ([6] + [99] * (h * w // 4)) * t + [102]
            modality, key = Modality.VIDEO, "video_grid_thw"
        else:
            images.append(grid)
            ids += [97] + [99] * (t * h * w // 4) + [96]
            modality, key = Modality.IMAGE, "image_grid_thw"
        item_format = (
            ("tensor", "list", "numpy")[index % 3]
            if grid_format == "mixed"
            else grid_format
        )
        metadata = (
            grid.tolist()
            if item_format == "list"
            else grid.numpy()
            if item_format == "numpy"
            else grid
        )
        items.append(
            MultimodalDataItem(modality=modality, model_specific_data={key: metadata})
        )
    ids += [7]
    expected, expected_delta = glm4v_module.MRotaryEmbedding.get_rope_index_glm4v(
        input_ids=torch.tensor([ids]),
        hf_config=processor.hf_config,
        image_grid_thw=torch.cat(images) if images else None,
        video_grid_thw=torch.cat(videos) if videos else None,
        attention_mask=None,
    )
    positions, delta = processor.compute_mrope_positions(ids, items)
    assert torch.equal(positions, expected.squeeze(1))
    assert torch.equal(delta, expected_delta)
    assert positions.dtype == expected.dtype
    assert positions.device == expected.device
    if media == ("square",):
        assert positions.tolist() == [
            [0, 1, 2, 2, 2, 2, 4, 5],
            [0, 1, 2, 2, 3, 3, 4, 5],
            [0, 1, 2, 3, 2, 3, 4, 5],
        ]
        assert delta.item() == -2


class _Glm5NextLikeVideoProcessor:
    fps = 2
    max_frames = 2048
    max_duration = 0
    max_image_tokens = 16384
    patch_size = 14
    merge_size = 2
    temporal_patch_size = 2


class _Glm4vLikeVideoProcessor:
    """GLM-4.1V/4.6V shape: no max_frames, HF sampler stops at max_duration * fps."""

    fps = 2
    max_duration = 300

    def sample_frames(self, metadata, fps=None):
        duration = min(metadata.duration, self.max_duration)
        count = int(duration * (fps or self.fps))
        return np.linspace(0, metadata.total_num_frames - 1, count, dtype=int)


class _FakeVideoReader:
    avg_fps = 30.0

    def __init__(self, seconds):
        self._num_frames = int(seconds * self.avg_fps)

    def __len__(self):
        return self._num_frames

    def get_frames_at(self, indices):
        return np.zeros((len(indices), 2, 2, 3), dtype=np.uint8)


def _video_defaults(processor, **server_video_config):
    return {**glm_processor_video_config(processor), **server_video_config}


def _merge_one(defaults, request):
    return _merge_glm_video_configs(defaults, [request])[0]


def test_glm_video_merge_does_not_inject_omitted_max_frames():
    """Any max_frames bypasses the HF sampler, so an fps-only request must not gain one."""
    defaults = _video_defaults(_Glm4vLikeVideoProcessor())
    assert _merge_one(defaults, {}) == defaults
    assert "max_frames" not in _merge_one(defaults, {"fps": 1})


@pytest.mark.parametrize(
    "server, request_config, key, expected",
    [
        ({}, {"fps": 60}, "fps", 2.0),
        ({}, {"max_frames": 1_000_000}, "max_frames", 2048),
        ({}, {"max_frames": 10**400}, "max_frames", 2048),
        ({}, {"max_image_tokens": 10**9}, "max_image_tokens", 16384),
        ({"max_frames": 4096}, {"max_frames": 10**6}, "max_frames", 4096),
        (
            {"max_tokens_per_frame": 512},
            {"max_tokens_per_frame": 10**6},
            "max_tokens_per_frame",
            512,
        ),
    ],
)
def test_glm_video_merge_clamps_request_to_deployment_limit(
    server, request_config, key, expected
):
    defaults = _video_defaults(_Glm5NextLikeVideoProcessor(), **server)
    assert _merge_one(defaults, request_config)[key] == expected


def test_glm_video_merge_keeps_tighter_request():
    defaults = _video_defaults(_Glm5NextLikeVideoProcessor())
    request = {
        "fps": 1,
        "max_frames": 8,
        "max_image_tokens": 1000,
        "max_tokens_per_frame": 100,
    }
    merged = _merge_one(defaults, request)
    assert {key: merged[key] for key in request} == request


@pytest.mark.parametrize("server", [{}, {"fps": 3}])
def test_glm4v_request_cannot_sample_more_frames_than_default(server):
    """A request max_frames switches to the fallback sampler; it must not exceed the HF default count."""
    processor = _Glm4vLikeVideoProcessor()
    defaults = _video_defaults(processor, **server)
    video = _FakeVideoReader(seconds=3600)

    def frame_count(request):
        frames, _ = glm_sample_and_decode_sync(
            video, _merge_one(defaults, request), processor
        )
        return len(frames)

    default_count = frame_count({})
    assert frame_count({"fps": 60, "max_frames": 1_000_000}) <= default_count


def _patch_glm_resizers(monkeypatch):
    monkeypatch.setattr(
        glm4v_module,
        "_resize_frames_to_max_tokens",
        lambda frames, max_tokens_per_frame: ("per_frame", max_tokens_per_frame),
    )
    monkeypatch.setattr(
        glm4v_module,
        "_pre_resize_frames_for_processor",
        lambda frames, **budget: ("presize",),
    )


def test_glm_decode_drops_request_per_frame_cap_over_pixel_budget(monkeypatch):
    """A request per-frame cap is kept only while its total pixels fit the shared budget.

    Per-frame resize counts 784 px per token and presize counts 1568, so 16384 tokens
    x 2 frames fits a 16384-token video budget exactly.
    """
    _patch_glm_resizers(monkeypatch)
    defaults = _video_defaults(_Glm5NextLikeVideoProcessor())
    config = _merge_one(defaults, {"max_tokens_per_frame": 16384})
    video = _FakeVideoReader(seconds=1)

    assert glm_decode_frames_at(video, [0, 1], config) == ("per_frame", 16384)
    assert glm_decode_frames_at(video, [0, 1, 2], config) == ("presize",)
    # A DP shard decides on the full clip length, not its own slice.
    assert glm_decode_frames_at(video, [0], config, budget_frame_count=3) == (
        "presize",
    )


def test_glm_decode_keeps_server_per_frame_mode(monkeypatch):
    _patch_glm_resizers(monkeypatch)
    defaults = _video_defaults(_Glm5NextLikeVideoProcessor(), max_tokens_per_frame=512)
    config = _merge_one(defaults, {"max_tokens_per_frame": 100})
    frames = glm_decode_frames_at(_FakeVideoReader(seconds=1), range(200), config)
    assert frames == ("per_frame", 100)


@pytest.mark.parametrize(
    "request_config",
    [
        {"fps": 0},
        {"fps": "fast"},
        {"fps": float("inf")},
        {"fps": float("nan")},
        {"max_frames": -1},
        {"max_frames": float("inf")},
    ],
)
def test_glm_video_merge_rejects_invalid_knobs(request_config):
    (key,) = request_config
    with pytest.raises(ValueError, match=key):
        _merge_glm_video_configs({}, [request_config])


@pytest.mark.parametrize(
    "field, value",
    [("fps", 0), ("fps", float("inf")), ("max_frames", 0), ("max_image_tokens", -1)],
)
def test_video_url_rejects_non_positive_knobs(field, value):
    with pytest.raises(ValidationError):
        ChatCompletionMessageContentVideoURL(url="video.mp4", **{field: value})


def test_glm5_video_presize_pads_frames_to_the_canvas():
    """Glm5NextVideoProcessor pads frames to the patch grid; stretching them moved every pixel."""
    budget = glm_processor_video_config(_Glm5NextLikeVideoProcessor())[
        "_presize_budget"
    ]
    frames = torch.randint(1, 256, (2, 360, 640, 3), dtype=torch.uint8)
    out = _pre_resize_frames_for_processor(frames, **budget)
    assert out.shape == (2, 364, 644, 3)
    assert torch.equal(out[:, :360, :640], frames)
    assert not out[:, 360:].any() and not out[:, :, 640:].any()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
