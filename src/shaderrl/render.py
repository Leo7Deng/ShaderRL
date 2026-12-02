import io
import multiprocessing
import time

import cairosvg
from PIL import Image

RENDER_WORKERS = 16
RENDER_TIMEOUT = 5  # seconds for one call of render_many

pool = None


def render_svg(svg_text: str, size: int = 512) -> Image.Image | None:
    start = svg_text.find("<svg")
    end = svg_text.rfind("</svg>")
    if start == -1 or end == -1:
        return None
    svg_text = svg_text[start : end + len("</svg>")]

    try:
        png_bytes = cairosvg.svg2png(
            bytestring=svg_text.encode("utf-8"),
            output_width=size,
            output_height=size,
            background_color="white",
        )
    except Exception:  # noqa: BLE001 - model output can be broken in any way
        return None

    if png_bytes is None:
        return None
    return Image.open(io.BytesIO(png_bytes)).convert("RGB")


def render_many(svg_texts: list[str], size: int = 512) -> list[Image.Image | None]:
    """Render several SVGs at once in worker processes.

    The model sometimes writes an SVG that takes minutes and gigabytes to draw.
    Any SVG not done within RENDER_TIMEOUT counts as failed (None).
    """
    global pool
    if pool is None:
        pool = multiprocessing.get_context("fork").Pool(RENDER_WORKERS)
    jobs = [pool.apply_async(render_svg, (text, size)) for text in svg_texts]
    deadline = time.perf_counter() + RENDER_TIMEOUT
    images = []
    timed_out = False
    for job in jobs:
        try:
            images.append(job.get(max(0.0, deadline - time.perf_counter())))
        except multiprocessing.TimeoutError:
            images.append(None)
            timed_out = True
    if timed_out:
        # A stuck worker cannot be interrupted, only killed. Start fresh next time.
        pool.terminate()
        pool = None
    return images
