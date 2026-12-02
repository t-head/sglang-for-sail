"""Drain a nonterminal DSpark result while the next Target Verify runs."""


def before_dspark_accept(process_previous, *, folded, has_grammar, has_watermark):
    if process_previous is not None and not (folded or has_grammar or has_watermark):
        process_previous()


def process_previous_dspark_result(result_queue, process):
    if len(result_queue) != 1:
        return
    batch, result = result_queue[0]
    if (
        not batch.forward_mode.is_decode()
        or not batch.spec_algorithm.is_dspark()
        or batch.is_extend_in_batch
        or not batch.reqs
        or batch.return_logprob
        or batch.return_hidden_states
        or batch.mamba_track_mask_cpu is not None
        or result.copy_done is None
        or result.next_token_ids is None
        or result.accept_lens is None
        or result.auxiliary_host_output is not None
        or result.routed_experts_output is not None
        or result.indexer_topk_output is not None
        or result.kv_weight_version_record is not None
    ):
        return

    # N+1 has already reserved its KV slots. Early postprocessing must not
    # retire any request or change the request-to-KV mapping. Limit this path
    # to plain generation with no EOS/stop handling and room for a full step.
    stride = result.speculative_output_stride or result.speculative_num_draft_tokens
    if (
        stride is None
        or stride < 1
        or any(
            not req.sampling_params.ignore_eos
            or req.sampling_params.stop_strs
            or req.sampling_params.stop_regex_strs
            or req.grammar is not None
            or req.beam_group is not None
            or req.return_sampling_mask
            or req.multimodal_inputs is not None
            or req.session is not None
            or req.to_finish is not None
            or req.discard_output_reason is not None
            or req.is_retracted
            or req.finished()
            or len(req.output_ids) + stride >= req.sampling_params.max_new_tokens
            for req in batch.reqs
        )
    ):
        return

    # Invalid accepted IDs also finish a request. Only inspect the committed
    # prefix of each row; padded IDs in the remaining slots are not emitted.
    result.copy_done.synchronize()
    tokens = result.next_token_ids.tolist()
    lengths = result.accept_lens.tolist()
    if len(lengths) != len(batch.reqs) or len(tokens) != len(lengths) * stride:
        return
    for row, (req, length) in enumerate(zip(batch.reqs, lengths)):
        if not 0 < length <= stride:
            return
        start = row * stride
        if any(
            token < 0 or (req.vocab_size is not None and token >= req.vocab_size)
            for token in tokens[start : start + length]
        ):
            return

    process(*result_queue.popleft())
