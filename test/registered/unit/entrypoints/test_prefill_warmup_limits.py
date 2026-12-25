import asyncio
import unittest

from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST
from sglang.srt.entrypoints.warmup import prefill_shapes, prefill_warmup_input_limit
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _RecordingEndpoint:
    def __init__(self, **limits):
        self.__dict__.update(limits)
        self.requests = []

    async def generate_request(self, req, _):
        self.requests.append(req)
        yield None


class TestPrefillWarmupLimits(CustomTestCase):
    def test_no_limits_preserves_the_original_shape_domain(self):
        endpoint = _RecordingEndpoint()
        asyncio.run(prefill_shapes("null", endpoint))
        sizes = [len(req.input_ids) for req in endpoint.requests]
        self.assertEqual((sizes[0], sizes[-1], len(sizes)), (64, 32768, 18))

    def test_uses_request_limit_and_keeps_pd_handoff_fields(self):
        for mode in ("null", "prefill"):
            with self.subTest(mode=mode):
                endpoint = _RecordingEndpoint(
                    context_len=8192, num_reserved_tokens=8, max_req_input_len=2048
                )
                asyncio.run(prefill_shapes(mode, endpoint))
                self.assertEqual(len(endpoint.requests[-1].input_ids), 2048)
                for req in endpoint.requests:
                    self.assertLessEqual(len(req.input_ids), 2048)
                    self.assertEqual(req.sampling_params["max_new_tokens"], 1)
                    if mode == "prefill":
                        self.assertEqual(req.bootstrap_room, 0)
                        self.assertEqual(req.bootstrap_host, FAKE_BOOTSTRAP_HOST)

    def test_rust_listener_limit_includes_the_reserved_and_output_tokens(self):
        limit = prefill_warmup_input_limit(63, 10, 2048)
        endpoint = _RecordingEndpoint(prefill_shape_limit=limit)
        asyncio.run(prefill_shapes("null", endpoint))
        self.assertEqual([len(req.input_ids) for req in endpoint.requests], [52])

    def test_cold_kv_limit_tightens_both_frontends(self):
        for endpoint in (
            _RecordingEndpoint(max_req_input_len=2048, cold_prefill_input_limit=1920),
            _RecordingEndpoint(prefill_shape_limit=2048, cold_prefill_input_limit=1920),
        ):
            asyncio.run(prefill_shapes("prefill", endpoint))
            sizes = [len(req.input_ids) for req in endpoint.requests]
            self.assertEqual(max(sizes), 1920)
            self.assertNotIn(2048, sizes)

    def test_no_legal_nonempty_shape_sends_no_requests(self):
        endpoint = _RecordingEndpoint(prefill_shape_limit=0)
        asyncio.run(prefill_shapes("null", endpoint))
        self.assertEqual(endpoint.requests, [])


if __name__ == "__main__":
    unittest.main()
