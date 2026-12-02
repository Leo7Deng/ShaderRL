from shaderrl.credit import DISCOUNT, credit_per_token


def close(a, b):
    return abs(a - b) < 1e-9


def test_token_that_finishes_a_intermediate_render_gets_the_full_improvement():
    # Three tokens, one intermediate render ending at character 10, inside the last token.
    credit = credit_per_token([0, 4, 8], [10], [0.5], 0.25)
    assert close(credit[2], 0.25)


def test_credit_fades_for_earlier_tokens():
    credit = credit_per_token([0, 4, 8], [10], [0.5], 0.25)
    assert close(credit[1], DISCOUNT * 0.25)
    assert close(credit[0], DISCOUNT**2 * 0.25)


def test_tokens_after_the_last_intermediate_render_get_nothing():
    credit = credit_per_token([0, 4, 8, 12, 16], [10], [0.5], 0.25)
    assert credit[3] == 0.0 and credit[4] == 0.0


def test_early_tokens_get_credit_from_every_later_intermediate_render():
    # Intermediate renders finish at token 1 (+0.2) and token 3 (+0.1).
    credit = credit_per_token([0, 5, 10, 15], [8, 18], [0.5, 0.6], 0.3)
    assert close(credit[3], 0.1)
    assert close(credit[1], 0.2 + DISCOUNT**2 * 0.1)


def test_a_shape_that_makes_the_picture_worse_gives_negative_credit():
    credit = credit_per_token([0, 5], [3, 8], [0.6, 0.4], 0.3)
    assert close(credit[1], -0.2)


def test_no_intermediate_renders_means_no_credit():
    assert credit_per_token([0, 3, 6], [], [], 0.3) == [0.0, 0.0, 0.0]
