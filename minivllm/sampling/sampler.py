"""Logits -> token ids (Step 11). Mirrors micro_vllm/sampling/sampler.py."""

import torch

from minivllm.executor.interface import ModelRunnerOutput, SampledToken
from minivllm.sampling.params import SamplingParams


def apply_top_k(logits: torch.Tensor, top_k: int | None) -> torch.Tensor:
    if top_k is None:
        return logits
    if top_k <= 0:
        raise ValueError("top_k must be positive or None")
    top_k = min(top_k, logits.size(-1))
    values, indices = torch.topk(logits, top_k)
    # fill in -inf
    mask = torch.full_like(logits, float('-inf'))
    # put those indices' values into the mask
    mask.scatter_(-1, indices, values)
    return mask

def apply_top_p(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """[Step 11] Nucleus filter on a 1-D row: keep the smallest set of highest
    probability tokens whose cumulative probability reaches top_p (the top-1
    token is always kept)."""
    sorted_logits, sorted_indices = logits.sort(dim=-1, descending=True)
    cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    
    # remove tokens with cumulative probability above top_p
    sorted_indices_to_remove = cumulative_probs > top_p
    mask = sorted_indices_to_remove & (sorted_indices_to_remove.cumsum(dim=-1) > 1)

    indices_to_remove = sorted_indices[mask]
    logits = logits.clone()
    logits[..., indices_to_remove] = float('-inf')
    return logits

class Sampler:
    def __call__(
        self,
        logits: torch.Tensor,
        request_ids: tuple[str, ...],
        params: tuple[SamplingParams, ...],
        sample_indices: tuple[int, ...],
    ) -> ModelRunnerOutput:
        """[Step 11] One row of logits per request -> ModelRunnerOutput."""
        sampled_tokens = []
    
        for i, request_id in enumerate(request_ids):
            assert logits.dim() == 2 and logits.size(0) == len(request_ids)
    
            logit_row = logits[i]
            token_id = self.sample_row(logit_row, params[i], sample_indices[i])
            sampled_token = SampledToken(request_id=request_id, token_id=token_id)
            sampled_tokens.append(sampled_token)

        return ModelRunnerOutput(sampled_tokens=sampled_tokens)

    def sample_row(self, logits: torch.Tensor, params: SamplingParams, sample_index: int) -> int:
        """[Step 11] Greedy = argmax. Otherwise: /temperature -> top-k -> top-p ->
        softmax -> multinomial. If params.seed is set use a fresh torch.Generator
        seeded with (seed + sample_index) so the k-th token of a request is
        reproducible no matter how requests were batched or preempted."""
        if params.is_greedy:
            return int(logits.argmax(dim=-1))
        if params.temperature is not None:
            logits = logits / params.temperature
        if params.top_k is not None:
            logits = apply_top_k(logits, params.top_k)
        elif params.top_p is not None:
            logits = apply_top_p(logits, params.top_p)
        if params.seed is not None:
            gen = torch.Generator().manual_seed(params.seed + sample_index)
        else:
            gen = None
        probs = torch.softmax(logits, dim=-1)
        return int(torch.multinomial(probs, num_samples=1, generator=gen))