import threading
import time

import pytest

from shaderrl import reward_service


def length_score(svgs, targets):
    return [float(len(svg)) for svg in svgs]


class BlockedScorer:
    """A fake score_batch whose first call waits until the test calls release().

    While it waits the service is "behind", and the test can pile up
    intermediate renders without depending on timing.
    """

    def __init__(self):
        self.batch_sizes = []
        self.started = threading.Event()
        self.release_event = threading.Event()

    def __call__(self, svgs, targets):
        self.batch_sizes.append(len(svgs))
        self.started.set()
        assert self.release_event.wait(timeout=5)
        return [float(len(svg)) for svg in svgs]

    def block_worker(self):
        # One intermediate render for answer 0, then wait until the worker is stuck scoring it.
        reward_service.submit(0, "x", None)
        assert self.started.wait(timeout=5)

    def release(self):
        self.release_event.set()


def test_scores_land_on_the_right_answer_in_order():
    reward_service.start(length_score)
    reward_service.submit(0, "a", None)
    reward_service.submit(1, "bbbb", None)
    reward_service.submit(0, "aa", None)
    reward_service.submit(1, "bbbbb", None, final=True)
    reward_service.submit(0, "aaa", None, final=True)
    results, stats = reward_service.finish()
    assert results == {0: [1.0, 2.0, 3.0], 1: [4.0, 5.0]}
    assert stats["scored"] == 5
    assert stats["skipped"] == 0


def test_targets_stay_next_to_their_svg():
    def score(svgs, targets):
        return [float(len(svg) * target) for svg, target in zip(svgs, targets)]

    reward_service.start(score)
    reward_service.submit(0, "aa", 10)
    reward_service.submit(1, "bbb", 100)
    results, _ = reward_service.finish()
    assert results == {0: [20.0], 1: [300.0]}


def test_submit_from_several_threads():
    def generate(answer):
        for k in range(1, 51):
            reward_service.submit(answer, "x" * (answer * 100 + k), None)

    reward_service.start(length_score)
    threads = [threading.Thread(target=generate, args=(answer,)) for answer in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    results, stats = reward_service.finish()

    assert stats["scored"] == 400
    for answer in range(8):
        assert results[answer] == [float(answer * 100 + k) for k in range(1, 51)]


def test_waiting_intermediate_renders_are_scored_in_one_batch():
    scorer = BlockedScorer()
    reward_service.start(scorer)
    scorer.block_worker()
    for k in range(20):
        reward_service.submit(1, "y" * (k + 1), None)
    scorer.release()
    results, stats = reward_service.finish()

    assert scorer.batch_sizes == [1, 20]
    assert stats["batches"] == 2
    assert results[1] == [float(k + 1) for k in range(20)]


def test_a_batch_is_never_larger_than_max_batch(monkeypatch):
    monkeypatch.setattr(reward_service, "MAX_BATCH", 4)
    scorer = BlockedScorer()
    reward_service.start(scorer)
    scorer.block_worker()
    for k in range(10):
        reward_service.submit(1, "y", None)
    scorer.release()
    results, stats = reward_service.finish()

    assert scorer.batch_sizes == [1, 4, 4, 2]
    assert results[1] == [1.0] * 10


def test_oldest_are_skipped_when_behind_but_never_a_final_one(monkeypatch):
    monkeypatch.setattr(reward_service, "MAX_WAITING", 5)
    scorer = BlockedScorer()
    reward_service.start(scorer)
    scorer.block_worker()
    # 20 intermediate renders pile up: 10 for answer 1, then 10 for answer 2.
    for answer in [1, 2]:
        for k in range(10):
            reward_service.submit(answer, "y", None, final=(k == 9))
    scorer.release()
    results, stats = reward_service.finish()

    # The 15 oldest that are not final are dropped, 5 stay.
    assert results[0] == [1.0]
    assert results[1] == [None] * 9 + [1.0]
    assert results[2] == [None] * 6 + [1.0] * 4
    assert stats["skipped"] == 15
    assert stats["scored"] == 6
    assert scorer.batch_sizes == [1, 5]


def test_final_intermediate_renders_are_kept_even_above_the_limit(monkeypatch):
    monkeypatch.setattr(reward_service, "MAX_WAITING", 2)
    scorer = BlockedScorer()
    reward_service.start(scorer)
    scorer.block_worker()
    for answer in range(1, 7):
        reward_service.submit(answer, "y", None, final=True)
    scorer.release()
    results, stats = reward_service.finish()

    assert stats["skipped"] == 0
    for answer in range(1, 7):
        assert results[answer] == [1.0]


def test_finish_with_nothing_submitted():
    reward_service.start(length_score)
    results, stats = reward_service.finish()
    assert results == {}
    assert stats == {"scored": 0, "skipped": 0, "batches": 0, "seconds": 0.0}


def test_time_inside_score_batch_is_counted():
    def slow_score(svgs, targets):
        time.sleep(0.05)
        return [0.0] * len(svgs)

    reward_service.start(slow_score)
    reward_service.submit(0, "a", None)
    _, stats = reward_service.finish()
    assert stats["seconds"] >= 0.04


def test_error_in_score_batch_is_raised_by_finish():
    def broken_score(svgs, targets):
        raise RuntimeError("renderer broke")

    reward_service.start(broken_score)
    reward_service.submit(0, "a", None)
    reward_service.submit(0, "aa", None)
    with pytest.raises(RuntimeError, match="renderer broke"):
        reward_service.finish()


def test_wrong_number_of_scores_is_an_error():
    reward_service.start(lambda svgs, targets: [])
    reward_service.submit(0, "a", None)
    with pytest.raises(ValueError):
        reward_service.finish()


def test_service_can_be_started_again():
    reward_service.start(length_score)
    reward_service.submit(0, "a", None)
    reward_service.finish()

    reward_service.start(length_score)
    reward_service.submit(5, "aa", None)
    results, stats = reward_service.finish()
    assert results == {5: [2.0]}
    assert stats["scored"] == 1
