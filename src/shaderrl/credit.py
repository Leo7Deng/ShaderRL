import time

import torch
from trl.trainer.grpo_trainer import GRPOTrainer

from shaderrl.checkpoints import find_checkpoints


def credit_per_token(token_char_positions, checkpoint_ends, checkpoint_scores, start_score):
    """For each token, how much the part it belongs to improved the picture.

    token_char_positions  the character in the answer text where each token starts
    checkpoint_ends       the character where each checkpoint ends
    checkpoint_scores     the score at each checkpoint
    start_score           the score of the empty picture, before any part
    A part is everything between two checkpoints. Tokens after the last
    checkpoint belong to no part and get 0.
    """
    credit = []
    part = 0  # which shape the current token is drawing
    for position in token_char_positions:
        # Past the end of this part, so the token is in a later one.
        while part < len(checkpoint_ends) and position >= checkpoint_ends[part]:
            part += 1
        if part == len(checkpoint_ends):
            credit.append(0.0)
        elif part == 0:
            credit.append(checkpoint_scores[0] - start_score)
        else:
            credit.append(checkpoint_scores[part] - checkpoint_scores[part - 1])
    return credit


def token_advantages(rewards, mask, num_generations):
    """Turn per-token rewards (answers x tokens) into advantages.

    Same idea as TRL: compare against the other answers to the same prompt.
    TRL has one number per answer. Here it is one number per token, so the
    mean and std are taken over all real tokens of the group.
    """
    advantages = torch.zeros_like(rewards)
    for g in range(0, rewards.size(0), num_generations):
        group = slice(g, g + num_generations)
        real = mask[group].bool()
        values = rewards[group][real]
        if values.numel() < 2:
            continue
        # advantages[group] is a view, so this writes into advantages
        advantages[group][real] = (values - values.mean()) / (values.std() + 1e-4)
    return advantages


class CheckpointGRPOTrainer(GRPOTrainer):
    # The reward function fills this in every step, one entry per answer:
    # (final score, score of the empty picture, list of checkpoint scores)
    answer_scores = []

    def _generate_and_score_completions(self, inputs):
        output = super()._generate_and_score_completions(inputs)
        start_time = time.perf_counter()
        ids = output["completion_ids"]
        mask = output["completion_mask"]
        tokenizer = self.processing_class

        rewards = torch.zeros(ids.shape)
        for i in range(ids.size(0)):
            final, start_score, checkpoint_scores = self.answer_scores[i]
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
            # out merges its part into the next one.
            scored = [k for k in range(len(checkpoint_scores)) if checkpoint_scores[k] is not None]
            checkpoint_ends = [checkpoint_ends[k] for k in scored]
            checkpoint_scores = [checkpoint_scores[k] for k in scored]

            credit = credit_per_token(token_char_positions, checkpoint_ends, checkpoint_scores, start_score)
            rewards[i, : len(tokens)] = final + torch.tensor(credit)

        # The loss accepts one advantage per token (answers x tokens)
        # in place of one per answer.
        output["advantages"] = token_advantages(rewards.to(ids.device), mask, self.num_generations)
        self._metrics["train"]["time/credit"].append(time.perf_counter() - start_time)
        return output
