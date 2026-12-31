import base64
import io
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import requests
from openai import OpenAI
from PIL import Image
from release_http import generate

TOOL = {
    "type": "function",
    "function": {
        "name": "lookup_weather",
        "description": "Look up the weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
TOOL_PROMPT = [
    {
        "role": "user",
        "content": "Call lookup_weather for Paris. Use the city name Paris.",
    }
]


def tool_result(url, model, stream, *, reasoning=False):
    client = OpenAI(api_key="test", base_url=url + "/v1", max_retries=0, timeout=180)
    response = client.chat.completions.create(
        model=model,
        messages=TOOL_PROMPT,
        tools=[TOOL],
        temperature=0,
        max_tokens=1024,
        stream=stream,
    )
    if stream:
        name, arguments, thought = "", "", ""
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            thought += getattr(delta, "reasoning_content", "") or ""
            for call in delta.tool_calls or []:
                assert call.index == 0
                if call.function:
                    name += call.function.name or ""
                    arguments += call.function.arguments or ""
    else:
        msg = response.choices[0].message
        assert len(msg.tool_calls or []) == 1
        fn = msg.tool_calls[0].function
        name, arguments = fn.name, fn.arguments
        thought = getattr(msg, "reasoning_content", "") or ""
    assert name == "lookup_weather"
    args = json.loads(arguments)
    assert args["city"].strip().casefold() == "paris"
    if reasoning:
        assert thought.strip()
    return name, args


@pytest.mark.parametrize("kind", ["dense", "moe"])
def test_M01_qwen4_chat(recipes, serve, kind):
    spec = recipes("M01").get(kind)
    if not spec:
        pytest.skip(f"M01: missing {kind} checkpoint")
    with serve(spec) as url:
        assert tool_result(url, spec["model"], False, reasoning=True) == tool_result(
            url, spec["model"], True, reasoning=True
        )


def test_M11_gigachat_tools(recipes, serve):
    spec = recipes("M11")
    with serve(spec) as url:
        assert tool_result(url, spec["model"], False) == tool_result(
            url, spec["model"], True
        )


def test_M13_minicpm_moe(recipes, serve):
    spec = recipes("M13")
    with serve(spec) as url:
        assert generate(url, text="The capital of France is")["text"].strip()
        tool_result(url, spec["model"], False)


def image_message(color):
    buf = io.BytesIO()
    Image.new("RGB", (96, 96), color).save(buf, "PNG")
    data = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    return [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data}},
                {
                    "type": "text",
                    "text": "Name this image's solid color. Answer with one word.",
                },
            ],
        }
    ]


def chat(url, model, messages):
    client = OpenAI(api_key="test", base_url=url + "/v1", timeout=180, max_retries=0)
    result = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=96,
        extra_body={"return_output_ids_in_sglext": True},
    )
    value = result.choices[0].message.content
    assert value and value.strip()
    ids = result.model_dump()["sglext"]["output_ids"][0]
    assert ids
    return ids


@pytest.mark.parametrize(
    "case,algorithm", [("M04", "DFLY"), ("M05", "NEXTN"), ("M05", "DSPARK")]
)
def test_multimodal_speculation(recipes, serve, case, algorithm):
    spec = recipes(case)
    messages = [image_message("red"), image_message("blue")]
    if case == "M04":
        messages.append([{"role": "user", "content": "Count from one to ten."}])
    with serve(spec) as url:
        expected = [chat(url, spec["model"], m) for m in messages]
    assert expected[0] != expected[1], "the reference must distinguish the two images"
    with serve(
        spec, ["--speculative-algorithm", algorithm, *spec["draft_args"][algorithm]]
    ) as url:
        assert [chat(url, spec["model"], m) for m in messages] == expected
        with ThreadPoolExecutor(max_workers=len(messages)) as pool:
            assert (
                list(pool.map(lambda m: chat(url, spec["model"], m), messages))
                == expected
            )
        info = requests.get(url + "/server_info", timeout=15)
        info.raise_for_status()
        assert (
            max(s["avg_spec_accept_length"] for s in info.json()["internal_states"]) > 1
        )


def test_M07_mistral_shared_kv_pp(recipes, serve):
    spec = recipes("M07")
    prompt = "Remember this blue key. " * 512 + "Which color was the key?"
    with serve(spec, ["--pp-size", "1"]) as url:
        expected = generate(url, text=prompt)["output_ids"]
    with serve(spec, ["--pp-size", str(spec["pp_size"])]) as url:
        assert spec["pp_size"] > 1
        assert generate(url, text=prompt)["output_ids"] == expected


def test_M12_zaya_window(recipes, serve):
    from transformers import AutoTokenizer

    spec = recipes("M12")
    tokenizer = AutoTokenizer.from_pretrained(spec["model"])
    golden = spec["golden"]
    window = spec["window"]
    for key, length in [("before", window - 1), ("after", window + 1)]:
        assert len(golden[key]["input_ids"]) == length
        assert all(0 <= t < len(tokenizer) for t in golden[key]["input_ids"])
    with serve(spec) as url:
        for key in ("before", "after"):
            sample = golden[key]
            assert sample["output_ids"]
            got = generate(
                url,
                input_ids=sample["input_ids"],
                sampling_params={
                    "temperature": 0,
                    "max_new_tokens": len(sample["output_ids"]),
                },
            )
            assert got["output_ids"] == sample["output_ids"]
        tool_result(url, spec["model"], False)


def test_M14_modernbert_embeddings(recipes, serve):
    spec = recipes("M14")
    vectors = np.asarray(spec["reference_vectors"], dtype=np.float64)
    assert len(spec["texts"]) >= 2 and len(vectors) == len(spec["texts"])
    with serve(spec, ["--is-embedding"]) as url:
        client = OpenAI(api_key="test", base_url=url + "/v1", timeout=120)
        result = client.embeddings.create(model=spec["model"], input=spec["texts"])
    got = np.asarray([item.embedding for item in result.data])
    assert got.shape == vectors.shape and np.isfinite(got).all()
    cosine = (got * vectors).sum(axis=1) / (
        np.linalg.norm(got, axis=1) * np.linalg.norm(vectors, axis=1)
    )
    assert np.all(cosine >= 1 - 1e-5), cosine
