import re
import shutil
from pathlib import Path

from openai import OpenAI

from shaderrl.render import render_svg
from shaderrl.reward import reward

OUT_DIR = Path("runs/test")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
PROMPT = "Draw a red circle. Reply with only SVG code"

TARGET_SVG = """<svg width="200" height="200" xmlns="http://www.w3.org/2000/svg">
  <circle cx="100" cy="100" r="50" fill="red"/>
</svg>"""

SVG_RE = re.compile(r"<svg\b.*?</svg>", re.DOTALL | re.IGNORECASE)


def extract_svg(text: str) -> str | None:
    """Pull the first <svg>...</svg> block out of a reply (handles ``` fences and extra prose)."""
    match = SVG_RE.search(text)
    return match.group(0) if match else None


# 1. Make a clean output folder FIRST, then save the target into it.
shutil.rmtree(OUT_DIR, ignore_errors=True)
OUT_DIR.mkdir(parents=True)

target = render_svg(TARGET_SVG)
if target is None:
    raise RuntimeError("Target SVG failed to render; check render_svg")
target.save(OUT_DIR / "target.png")

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")

response = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": PROMPT}],
    max_tokens=300,
    n=4,
)

for i, choice in enumerate(response.choices):
    text = choice.message.content or ""
    print(f"\n=== answer {i} ===")
    print(text.strip())

    svg = extract_svg(text)
    if svg is None:
        print("-> no <svg> block found")
        continue

    image = render_svg(svg)
    if image is None:
        print("-> could not render")
        continue

    path = OUT_DIR / f"gen_{i}.png"
    image.save(path)
    print(f"-> saved {path}")
    print(f"-> reward: {reward(image, target)}")