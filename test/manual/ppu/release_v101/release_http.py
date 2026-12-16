import requests


def generate(url, **request):
    payload = {"sampling_params": {"temperature": 0, "max_new_tokens": 32}, **request}
    res = requests.post(url + "/generate", json=payload, timeout=180)
    res.raise_for_status()
    result = res.json()
    assert result["output_ids"], result
    return result


def counter(url, name, labels=None):
    from prometheus_client.parser import text_string_to_metric_families

    response = requests.get(url + "/metrics", timeout=20)
    response.raise_for_status()
    return sum(
        sample.value
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
        if sample.name == name and (labels or {}).items() <= sample.labels.items()
    )
