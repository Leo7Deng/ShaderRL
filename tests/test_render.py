import time

from shaderrl import render
from shaderrl.render import render_many

GOOD = '<svg width="10" height="10" xmlns="http://www.w3.org/2000/svg"><circle r="5"/></svg>'


def slow_render(text, size):
    time.sleep(60)


def test_render_many_keeps_order_and_marks_failures():
    images = render_many([GOOD, "not svg", GOOD], 32)
    assert images[0] is not None and images[2] is not None
    assert images[1] is None
    assert images[0].size == (32, 32)


def test_render_many_gives_up_on_a_stuck_svg(monkeypatch):
    # Workers are forked, so they see the patched slow function.
    monkeypatch.setattr(render, "render_svg", slow_render)
    monkeypatch.setattr(render, "RENDER_TIMEOUT", 0.5)
    monkeypatch.setattr(render, "pool", None)
    start = time.perf_counter()
    assert render_many(["a", "b"], 32) == [None, None]
    assert time.perf_counter() - start < 5
    monkeypatch.undo()
    assert render_many([GOOD], 32)[0] is not None  # a new pool works again
