from shaderrl.intermediate import find_intermediate_renders
from shaderrl.render import render_svg

HEAD = '<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">'


def test_one_intermediate_render_per_shape():
    text = HEAD + '<circle r="5"/><rect width="5" height="5"/><circle r="9"/></svg>'
    renders = find_intermediate_renders(text)
    assert len(renders) == 3
    assert renders[0][1] == HEAD + '<circle r="5"/></svg>'
    assert renders[2][1] == text


def test_end_points_into_the_text():
    text = "```xml\n" + HEAD + '<circle r="5"/><rect width="5" height="5"/></svg>\n```'
    for end, _ in find_intermediate_renders(text):
        assert text[:end].endswith("/>")


def test_open_group_is_closed():
    text = HEAD + '<g fill="red"><circle r="5"/><circle r="9"/></g><rect width="5" height="5"/></svg>'
    renders = find_intermediate_renders(text)
    assert len(renders) == 3  # two circles and the rect, nothing extra for </g>
    assert renders[0][1] == HEAD + '<g fill="red"><circle r="5"/></g></svg>'


def test_shape_with_closing_tag():
    text = HEAD + '<text x="1" y="9">hi</text><path d="M0 0L5 5"></path></svg>'
    assert len(find_intermediate_renders(text)) == 2


def test_nothing_inside_defs():
    text = HEAD + '<defs><linearGradient id="a"><stop offset="0"/></linearGradient></defs><rect width="5" height="5" fill="url(#a)"/></svg>'
    assert len(find_intermediate_renders(text)) == 1


def test_comments_and_no_svg():
    assert find_intermediate_renders("I cannot draw that") == []
    text = HEAD + "<!-- a circle --><circle r=\"5\"/></svg>"
    assert len(find_intermediate_renders(text)) == 1


def test_cut_off_text_still_gives_finished_shapes():
    text = HEAD + '<circle r="5"/><rect width="5" hei'
    renders = find_intermediate_renders(text)
    assert len(renders) == 1
    assert render_svg(renders[0][1], 32) is not None


def test_every_intermediate_render_renders():
    text = HEAD + '<g><circle cx="50" cy="50" r="40" fill="red"/><g><rect width="20" height="20"/></g></g><text x="5" y="50">a</text></svg>'
    for _, svg in find_intermediate_renders(text):
        assert render_svg(svg, 32) is not None


def test_streaming_gives_the_same_intermediate_renders():
    # Reading the text a few characters at a time must find the same
    # intermediate renders as reading it all at once.
    text = "Here:\n" + HEAD + '<g fill="red"><circle r="5"/><text>a</text></g><defs><stop/></defs><rect width="5" height="5"/></svg> done'
    full = find_intermediate_renders(text)
    seen = []
    for n in range(len(text) + 1):
        partial = find_intermediate_renders(text[:n])
        assert partial == full[: len(partial)]
        seen = partial
    assert seen == full