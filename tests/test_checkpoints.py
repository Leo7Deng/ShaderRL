from shaderrl.checkpoints import find_checkpoints
from shaderrl.render import render_svg

HEAD = '<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">'


def test_one_checkpoint_per_shape():
    text = HEAD + '<circle r="5"/><rect width="5" height="5"/><circle r="9"/></svg>'
    checkpoints = find_checkpoints(text)
    assert len(checkpoints) == 3
    assert checkpoints[0][1] == HEAD + '<circle r="5"/></svg>'
    assert checkpoints[2][1] == text


def test_end_points_into_the_text():
    text = "```xml\n" + HEAD + '<circle r="5"/><rect width="5" height="5"/></svg>\n```'
    for end, _ in find_checkpoints(text):
        assert text[:end].endswith("/>")


def test_open_group_is_closed():
    text = HEAD + '<g fill="red"><circle r="5"/><circle r="9"/></g><rect width="5" height="5"/></svg>'
    checkpoints = find_checkpoints(text)
    assert len(checkpoints) == 3  # two circles and the rect, nothing extra for </g>
    assert checkpoints[0][1] == HEAD + '<g fill="red"><circle r="5"/></g></svg>'


def test_shape_with_closing_tag():
    text = HEAD + '<text x="1" y="9">hi</text><path d="M0 0L5 5"></path></svg>'
    assert len(find_checkpoints(text)) == 2


def test_nothing_inside_defs():
    text = HEAD + '<defs><linearGradient id="a"><stop offset="0"/></linearGradient></defs><rect width="5" height="5" fill="url(#a)"/></svg>'
    assert len(find_checkpoints(text)) == 1


def test_comments_and_no_svg():
    assert find_checkpoints("I cannot draw that") == []
    text = HEAD + "<!-- a circle --><circle r=\"5\"/></svg>"
    assert len(find_checkpoints(text)) == 1


def test_cut_off_text_still_gives_finished_shapes():
    text = HEAD + '<circle r="5"/><rect width="5" hei'
    checkpoints = find_checkpoints(text)
    assert len(checkpoints) == 1
    assert render_svg(checkpoints[0][1], 32) is not None


def test_every_checkpoint_renders():
    text = HEAD + '<g><circle cx="50" cy="50" r="40" fill="red"/><g><rect width="20" height="20"/></g></g><text x="5" y="50">a</text></svg>'
    for _, svg in find_checkpoints(text):
        assert render_svg(svg, 32) is not None


def test_streaming_gives_the_same_checkpoints():
    # Reading the text a few characters at a time must find the same
    # checkpoints as reading it all at once.
    text = "Here:\n" + HEAD + '<g fill="red"><circle r="5"/><text>a</text></g><defs><stop/></defs><rect width="5" height="5"/></svg> done'
    full = find_checkpoints(text)
    seen = []
    for n in range(len(text) + 1):
        partial = find_checkpoints(text[:n])
        assert partial == full[: len(partial)]
        seen = partial
    assert seen == full