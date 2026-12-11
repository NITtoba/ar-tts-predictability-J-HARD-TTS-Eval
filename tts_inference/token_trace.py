"""Collect model and greedy-policy token probabilities during one-token-at-a-time generation."""

import math

import torch
from transformers import RepetitionPenaltyLogitsProcessor


TRACE_FIELDS = (
    "selected_token_ids",
    "selected_logprobs_model",
    "selected_logprobs_policy",
    "p_eos_model",
    "p_end_semantic_model",
    "p_eos_policy",
    "p_end_semantic_policy",
)


class GreedyTraceProcessor:
    """Apply repetition penalty once and record raw/policy scores for one utterance."""

    def __init__(self, eos_id, end_semantic_id, repetition_penalty):
        if eos_id is None or end_semantic_id is None or eos_id == end_semantic_id:
            raise ValueError("EOS and end_semantic must be distinct token IDs")
        if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
            raise ValueError("repetition penalty must be positive and finite")
        self.eos_id = eos_id
        self.end_semantic_id = end_semantic_id
        self.penalty_value = repetition_penalty
        self.penalty = RepetitionPenaltyLogitsProcessor(repetition_penalty)
        self.steps = []

    def __call__(self, input_ids, raw_scores):
        if input_ids.ndim != 2 or raw_scores.ndim != 2 or raw_scores.shape[0] != 1:
            raise ValueError("greedy inference requires a batch size of one")
        if max(self.eos_id, self.end_semantic_id) >= raw_scores.shape[1]:
            raise ValueError("special token ID outside vocabulary")
        policy_scores = self.penalty(input_ids, raw_scores.clone())
        selected = policy_scores.argmax(dim=-1)

        def probabilities(scores):
            scores = scores.float()
            log_z = torch.logsumexp(scores, dim=-1)
            return (
                scores.gather(1, selected[:, None]).squeeze(1) - log_z,
                torch.exp(scores[:, self.eos_id] - log_z),
                torch.exp(scores[:, self.end_semantic_id] - log_z),
            )

        model_logp, model_eos, model_end = probabilities(raw_scores)
        policy_logp, policy_eos, policy_end = probabilities(policy_scores)
        self.steps.append(tuple(value.detach() for value in (
            selected, model_logp, policy_logp, model_eos, model_end, policy_eos, policy_end
        )))
        return policy_scores

    def to_cpu(self):
        return {
            "eos_token_id": self.eos_id,
            "end_semantic_token_id": self.end_semantic_id,
            "repetition_penalty": self.penalty_value,
            **{
                key: torch.stack([step[i] for step in self.steps]).flatten().cpu().tolist()
                for i, key in enumerate(TRACE_FIELDS)
            },
        }


def finish_trace(trace, generated_token_ids):
    """Check token/logit agreement; generation ends on EOS, never end_semantic."""
    generated = list(generated_token_ids)
    if not generated or trace["selected_token_ids"] != generated:
        raise ValueError("generated tokens do not match greedy logits trace")
    eos = trace["eos_token_id"]
    if eos in generated[:-1]:
        raise ValueError("generated tokens continue after EOS")
    for key in TRACE_FIELDS[1:]:
        if len(trace[key]) != len(generated) or not all(math.isfinite(x) for x in trace[key]):
            raise ValueError(f"invalid trace values: {key}")
    return {
        **trace,
        "generated_token_ids": generated,
        "surprisal_model_nats": [-v for v in trace["selected_logprobs_model"]],
        "surprisal_policy_nats": [-v for v in trace["selected_logprobs_policy"]],
        "finish_reason": "eos" if generated[-1] == eos else "max_new_tokens_or_context_limit",
    }