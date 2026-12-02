import re

TAG = re.compile(r"<[^>]*>")
TAG_NAME = re.compile(r"</?\s*([\w:-]+)")

# Things inside these draw nothing by themselves, so no intermediate render there.
NO_DRAW = {
    "defs", "style", "clipPath", "mask", "linearGradient", "radialGradient",
    "pattern", "symbol", "marker", "filter", "title", "desc", "metadata",
}


def find_intermediate_renders(text: str) -> list[tuple[int, str]]:
    """Find every point in the text where a shape was just finished.

    Returns a list of (end, partial_svg):
      end          position in text right after the finished shape
      partial_svg  the SVG up to that point, with open tags closed so it renders
    """
    start = text.find("<svg")
    if start == -1:
        return []

    renders = []
    open_tags = []  # (tag name, how many intermediate renders existed when it opened)
    seen_root = False

    for match in TAG.finditer(text, start):
        tag = match.group(0)
        if tag.startswith("<!") or tag.startswith("<?"):
            continue  # comment or xml header
        name_match = TAG_NAME.match(tag)
        if name_match is None:
            continue
        name = name_match.group(1)

        if not seen_root:
            seen_root = True  # this is the opening <svg ...> tag
            continue

        if tag.startswith("</"):
            names = [n for n, _ in open_tags]
            if name not in names:
                if name == "svg":
                    break  # the end of the drawing
                continue  # closing tag that was never opened
            while True:
                opened_name, count_at_open = open_tags.pop()
                if opened_name == name:
                    break
            # A group whose last child already gave an intermediate render adds nothing new.
            finished = len(renders) == count_at_open
        elif tag.endswith("/>"):
            finished = True
        else:
            open_tags.append((name, len(renders)))
            finished = False

        if not finished or name in NO_DRAW:
            continue
        if any(n in NO_DRAW for n, _ in open_tags):
            continue

        end = match.end()
        closing = "".join(f"</{n}>" for n, _ in reversed(open_tags))
        renders.append((end, text[start:end] + closing + "</svg>"))

    return renders