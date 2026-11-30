"""Readable paged attention (Step 9). Mirrors micro_vllm/attention/operators/reference.py.

One call handles a mixed batch: request A may be prefilling 100 tokens while
request B decodes 1 token, all in the same flat [T, H, D] tensors. Production
engines replace the Python loop below with one fused kernel (FlashAttention
varlen / PagedAttention / micro-vllm's triton_paged.py); the math is identical.
"""

import math

import torch

from minivllm.attention.metadata import AttentionMetadata, gather_kv_cache, write_kv_cache


def paged_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layer_kv_cache: torch.Tensor,
    metadata: AttentionMetadata,
) -> torch.Tensor:
    """[Step 9] query/key/value: [T, H, D] for the NEW tokens only. Returns [T, H, D].

    1. write the new K/V into the cache (so a token can attend to itself),
    2. per request, gather its full history [0, context_len) from the cache,
    3. causal mask: the query at absolute position p sees keys 0..p, where the
       request's queries occupy positions [context_len - q_len, context_len),
    4. softmax(QK^T / sqrt(D)) V in float32, cast back to query dtype.
    """
    # Step 1: write the new K/V into the cache
    write_kv_cache(key, value, layer_kv_cache, metadata.slot_mapping)

    req_count = metadata.num_requests
    outputs = []
    for b in range(req_count):
        context_len = metadata.context_lens[b]
        k, v = gather_kv_cache(layer_kv_cache, metadata.block_tables[b], context_len, metadata.block_size)
        q_len = metadata.query_start_loc[b+1] - metadata.query_start_loc[b]
        q = query[metadata.query_start_loc[b]:metadata.query_start_loc[b+1]]
        q_type = q.dtype
        # do transpose
        q, k, v = q.transpose(0, 1).to(torch.float32), k.transpose(0, 1).to(torch.float32), v.transpose(0, 1).to(torch.float32)
        # causal mask
        attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        # lower-triangular mask for causal attention
        ones = torch.ones(q_len, context_len - q_len, device=q.device)
        tri = torch.ones(q_len, q_len, device=q.device).tril()
        causal_mask = torch.cat([ones, tri], dim=-1)

        attn_scores = attn_scores.masked_fill(causal_mask.logical_not(), float('-inf'))
        attn_probs = torch.softmax(attn_scores, dim=-1)
        out = torch.matmul(attn_probs, v)
        out = out.to(q_type)
        outputs.append(out.transpose(0, 1))

    return torch.cat(outputs, dim=0)