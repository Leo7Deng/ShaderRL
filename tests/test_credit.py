import torch

from shaderrl.credit import credit_per_token, token_advantages


def test_each_token_gets_the_improvement_of_its_part():
    # Text positions: part one ends at 10, part two at 20, then a closing tag.
    token_char_positions = [0, 4, 8, 12, 16, 20, 24]
    credit = credit_per_token(token_char_positions, [10, 20], [0.5, 0.75], 0.25)
    assert credit == [0.25, 0.25, 0.25, 0.25, 0.25, 0.0, 0.0]


def test_a_part_that_makes_the_picture_worse_is_negative():
    credit = credit_per_token([0, 5], [5, 10], [0.6, 0.4], 0.3)
    assert abs(credit[0] - 0.3) < 1e-9
    assert abs(credit[1] + 0.2) < 1e-9


def test_token_across_a_checkpoint_belongs_to_the_part_it_finishes():
    # The token starting at 8 runs past the checkpoint at 10.
    assert credit_per_token([8, 12], [10], [0.5], 0.0) == [0.5, 0.0]


def test_no_checkpoints_means_no_improvement():
    assert credit_per_token([0, 3, 6], [], [], 0.3) == [0.0, 0.0, 0.0]


def test_advantages_average_to_zero_over_real_tokens():
    rewards = torch.tensor([[0.9, 0.7, 0.0], [0.2, 0.2, 0.2]])
    mask = torch.tensor([[1, 1, 0], [1, 1, 1]])
    advantages = token_advantages(rewards, mask, num_generations=2)
    assert abs(advantages[mask.bool()].mean()) < 1e-6
    assert advantages[0, 2] == 0  # padding stays 0
    assert advantages[0, 0] > advantages[0, 1] > advantages[1, 0]


def test_groups_are_kept_apart():
    # Two prompts with two answers each. The second group has much higher
    # rewards, but each group is only compared with itself.
    rewards = torch.tensor([[0.1], [0.2], [0.8], [0.9]])
    mask = torch.ones(4, 1)
    advantages = token_advantages(rewards, mask, num_generations=2)
    assert torch.allclose(advantages[:2], advantages[2:], atol=1e-4)
