"""PP output exchange must not cross-deadlock with two microbatches in flight.

Each scheduler loop iteration, every PP rank sends one microbatch's output
downstream (the last rank returns it to rank 0, earlier ranks relay it on) and
receives another microbatch's output from upstream. NCCL p2p ops between a peer
pair are serialized on one stream, and a device send only completes on its own
while the peer's connection buffer has free slots (about two ops over NET/IB, so
any cross-node PP); after that it waits for the peer's matching recv. If every
rank posts its send first, each rank's send sits ahead of the recv its peer's
send is waiting for, and both GPUs hang. Model the worst case, where every send
must rendezvous with the peer's recv at the head of its stream.
"""

import os
import unittest
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin as pp_mod  # noqa: E402
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _posted_output_ops(
    pp_rank,
    spec_relay,
    send_msg,
    recv_msg,
    *,
    last_stage_ordering=False,
    overlap=False,
    pp_size=2,
    tp_size=1,
    **server_args,
):
    """Device p2p ops one PP rank posts for one output exchange, in stream order.

    Distinguish a wait on the schedule stream from one on the PP comm stream.
    """
    ops = []
    scheduler = SchedulerPPMixin()
    scheduler.pp_group = SimpleNamespace(
        is_first_rank=pp_rank == 0, is_last_rank=pp_rank == pp_size - 1
    )
    scheduler.schedule_stream = SimpleNamespace(
        wait_event=lambda event: ops.append(("wait", event))
    )
    scheduler.forward_stream = object()
    scheduler.device = "cuda"
    scheduler.token_to_kv_pool_allocator = None
    scheduler.spec_algorithm = SimpleNamespace(is_none=lambda: not spec_relay)
    comm_stream = SimpleNamespace(
        wait_event=lambda event: ops.append(("comm-wait", event))
    )
    scheduler.copy_stream = SimpleNamespace(
        wait_stream=lambda stream: None, wait_event=lambda event: None
    )
    scheduler.copy_stream_ctx = nullcontext()
    scheduler.device_module = SimpleNamespace(
        Event=lambda: SimpleNamespace(record=lambda stream: None),
        current_stream=lambda: scheduler.schedule_stream,
        stream=lambda stream: mock.patch.object(
            scheduler.device_module, "current_stream", return_value=stream
        ),
    )
    scheduler._pp_prep_batch_result = lambda *args: SimpleNamespace(logits_output=None)

    def send(*args):
        ops.append(("send", send_msg))
        return []

    def recv():
        ops.append(("recv", recv_msg))
        return {}, None

    scheduler._pp_send_output_to_next_stage = send
    scheduler._pp_recv_dict_from_prev_stage = recv
    target = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[object(), object()],
        contains_last_prefill_chunk=True,
        return_logprob=True,
    )
    with (
        published_topology(
            role="scheduler",
            ranks={"world_rank": pp_rank * tp_size},
            pp_size=pp_size,
            tp_size=tp_size,
            **server_args,
        ),
        envs.SGLANG_PP_COMM_OVERLAP.override(overlap),
        envs.SGLANG_ENABLE_PP_SPEC.override(True),
        mock.patch.object(pp_mod.torch.cuda, "is_available", return_value=True),
        mock.patch.object(pp_mod, "allocate_distinct_stream", return_value=comm_stream),
    ):
        scheduler.init_pp_loop_state()
        scheduler.enable_pp_last_stage_stream_ordering = last_stage_ordering
        scheduler._pp_spec_relay = spec_relay
        scheduler.launch_event = "own-forward"
        scheduler._pp_send_recv_and_preprocess_output_tensors(
            0, 1, [None, target], [None, None], deque(), None
        )
    return ops


class TestPPOutputExchangeOrder(CustomTestCase):
    def test_two_in_flight_output_exchange_does_not_cross_deadlock(self):
        for spec_relay in (False, True):
            with (
                self.subTest(spec_relay=spec_relay),
                envs.SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD.override(False),
            ):
                # Rank 1 (last) returns output A to rank 0 while rank 0 relays
                # output B (received last iteration) on to rank 1.
                streams = [
                    deque(_posted_output_ops(0, spec_relay, "relay-B", "output-A")),
                    deque(_posted_output_ops(1, spec_relay, "output-A", "relay-B")),
                ]
                self.assertEqual([len(s) for s in streams], [2, 2])
                while streams[0] or streams[1]:
                    heads = {streams[0][0], streams[1][0]}
                    kinds = sorted(kind for kind, _ in heads)
                    self.assertTrue(
                        kinds == ["recv", "send"] and len({m for _, m in heads}) == 1,
                        f"PP output exchange deadlocks: rank0={list(streams[0])}, "
                        f"rank1={list(streams[1])}",
                    )
                    streams[0].popleft()
                    streams[1].popleft()

    def test_last_stage_ordering_fences_the_relay_before_sending_its_output(self):
        with envs.SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD.override(True):
            self.assertEqual(
                _posted_output_ops(
                    1, False, "output", "relay", last_stage_ordering=True
                ),
                [("wait", "own-forward"), ("recv", "relay"), ("send", "output")],
            )

    def test_sail_ipc_defaults_to_waiting_only_before_the_first_stage_recv(self):
        flag = envs.SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD
        send, recv = ("send", "relay"), ("recv", "output")
        for sail, ipc in ((True, True), (True, False), (False, True)):
            with (
                self.subTest(sail=sail, ipc=ipc),
                mock.patch.dict(os.environ),
                mock.patch("sglang.srt.environ._default_sail", return_value=sail),
                envs.SGLANG_OPT_SAIL_IPC_COLLECTIVES.override(ipc),
            ):
                flag.clear()
                self.assertEqual(
                    _posted_output_ops(0, False, "relay", "output", tp_size=1),
                    [send, recv],
                )
                for size in (2, 4):
                    topology = dict(pp_size=size, tp_size=2)
                    ops = _posted_output_ops(0, False, "relay", "output", **topology)
                    expected = (
                        [send, ("wait", "own-forward"), recv]
                        if sail and ipc
                        else [send, recv]
                    )
                    self.assertEqual(ops, expected)
                    self.assertEqual(
                        _posted_output_ops(1, False, "relay", "output", **topology),
                        [recv, send],
                    )
                with flag.override(False):
                    self.assertEqual(
                        _posted_output_ops(0, False, "relay", "output", tp_size=2),
                        [send, recv],
                    )

    def test_overlap_waits_on_the_communication_stream_before_recv(self):
        with envs.SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD.override(True):
            ops = _posted_output_ops(
                0, False, "relay", "output", overlap=True, tp_size=2
            )
        self.assertEqual(
            ops, [("send", "relay"), ("comm-wait", "own-forward"), ("recv", "output")]
        )

    def test_only_first_rank_fences_output_recv_on_its_forward(self):
        """With the fence on, rank 0 must not post its output recv before its own
        forward finishes: an early recv holds an SM through the forward and hangs
        flashinfer MLA."""
        with envs.SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD.override(True):
            self.assertEqual(
                _posted_output_ops(0, False, "relay", "output", tp_size=1),
                [("send", "relay"), ("wait", "own-forward"), ("recv", "output")],
            )
            # Later ranks receive relays that already exist, the spec relay
            # exchanges before its forward, and depth > 0 receives before launch.
            for pp_rank, spec_relay, server_args in (
                (1, False, {}),
                (0, True, {}),
                (0, False, {"pp_async_batch_depth": 1}),
            ):
                with self.subTest(
                    pp_rank=pp_rank, spec_relay=spec_relay, **server_args
                ):
                    ops = _posted_output_ops(
                        pp_rank, spec_relay, "relay", "output", **server_args
                    )
                    self.assertNotIn(("wait", "own-forward"), ops)


class TestPPOutputSkipWhileCapturingRoutedExperts(CustomTestCase):
    def test_middle_prefill_chunks_keep_their_output_message(self):
        """The output message carries a chunk's routed experts to the first
        stage; skipping it returns zeros for that chunk's tokens."""
        middle_chunk = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            reqs=[object()],
            pp_linker_load=False,
            contains_last_prefill_chunk=False,
            return_logprob=False,
        )
        with envs.SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM.override(True):
            for capturing in (False, True):
                features = SimpleNamespace(enable_return_routed_experts=capturing)
                with (
                    self.subTest(capturing=capturing),
                    mock.patch.object(
                        pp_mod,
                        "get_exec",
                        return_value=SimpleNamespace(features=features),
                    ),
                ):
                    self.assertEqual(
                        pp_mod._pp_can_skip_output_comm(middle_chunk), not capturing
                    )


if __name__ == "__main__":
    unittest.main()
