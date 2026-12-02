import time

import torch
from trl.trainer.grpo_trainer import GRPOTrainer

from shaderrl.checkpoints import find_checkpoints

# Both from the IR4RL paper (their SVG settings).
DISCOUNT = 0.9  # how fast credit fades for tokens further before a checkpoint
PROCESS_WEIGHT = 10.0  # how much the per-token credit counts next to the final score


def credit_per_token(token_char_positions, checkpoint_ends, checkpoint_scores, start_score):
    """For each token, the credit it gets for the improvements that came after it.

    token_char_positions  the character in the answer text where each token starts
    checkpoint_ends       the character where each checkpoint ends
    checkpoint_scores     the score at each checkpoint
    start_score           the score of the empty picture, before any shape

    This is the rule from IR4RL. A checkpoint's improvement is its score minus
    the score before it. Every token up to the checkpoint gets a share of that
    improvement, and the share shrinks by DISCOUNT for each token of distance.
    """
    credit = [0.0] * len(token_char_positions)
    previous_score = start_score
    for end, score in zip(checkpoint_ends, checkpoint_scores):
        improvement = score - previous_score
        previous_score = score
        # The token that finishes this checkpoint: the last one starting before its end.
        last = 0
        for t in range(len(token_char_positions)):
            if token_char_positions[t] < end:
                last = t
        for t in range(last + 1):
            credit[t] += DISCOUNT ** (last - t) * improvement
    return credit


class CheckpointGRPOTrainer(GRPOTrainer):
    # The reward function fills this in every step, one entry per answer:
    # (score of the empty picture, list of checkpoint scores)
    answer_scores = []

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        start_time = time.perf_counter()
        ids = output["completion_ids"]
        mask = output["completion_mask"]
        tokenizer = self.processing_class

        credit = torch.zeros(ids.shape)
        for i in range(ids.size(0)):
            start_score, checkpoint_scores = self.answer_scores[i]
            tokens = ids[i, : int(mask[i].sum())].tolist()

            # A token starts where the text of all tokens before it ends.
            token_char_positions = []
            for t in range(len(tokens)):
                token_char_positions.append(len(tokenizer.decode(tokens[:t], skip_special_tokens=True)))
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            checkpoint_ends = [end for end, _ in find_checkpoints(text)]
            if len(checkpoint_ends) != len(checkpoint_scores):
                # should not happen, fall back to the final score only
                checkpoint_ends, checkpoint_scores = [], []
            # A checkpoint the reward service skipped has no score. Leaving it
            # out merges its improvement into the next one.
            scored = [k for k in range(len(checkpoint_scores)) if checkpoint_scores[k] is not None]
            checkpoint_ends = [checkpoint_ends[k] for k in scored]
            checkpoint_scores = [checkpoint_scores[k] for k in scored]

            row = credit_per_token(token_char_positions, checkpoint_ends, checkpoint_scores, start_score)
            credit[i, : len(tokens)] = torch.tensor(row)

        # TRL's advantage is one number per answer, from the final score.
        # Adding the credit makes it one number per token (answers x tokens),
        # which the loss also accepts.
        advantages = output["advantages"][:, None] + PROCESS_WEIGHT * credit.to(ids.device)
        output["advantages"] = advantages * mask
        self._metrics["train"]["time/credit"].append(time.perf_counter() - start_time)
        return output
