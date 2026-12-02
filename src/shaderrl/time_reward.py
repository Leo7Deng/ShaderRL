"""Measure how long the reward costs compared to generation.

Run with the vLLM server already up:
    uv run python scripts/time_reward.py
"""

import os
import random
import time
from concurrent.futures import ProcessPoolExecutor

from shaderrl.render import render_svg

NUM_PROGRAMS = 100      # programs in one training step
NUM_INTERMEDIATE = 10    # partial programs scored per program
IMAGE_SIZE = 224        # DreamSim resizes to 224 anyway
SCORE_BATCH = 64
GEN_MAX_TOKENS = 512
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

COLORS = ["red", "blue", "green", "orange", "purple", "black", "gold"]


def make_svg(num_shapes):
    """A fake program with num_shapes shapes, like an intermediate render after that many shapes."""
    shapes = []
    for _ in range(num_shapes):
        color = random.choice(COLORS)
        x = random.randint(20, 236)
        y = random.randint(20, 236)
        s = random.randint(10, 60)
        if random.random() < 0.5:
            shapes.append(f'<circle cx="{x}" cy="{y}" r="{s}" fill="{color}"/>')
        else:
            shapes.append(f'<rect x="{x}" y="{y}" width="{s}" height="{s}" fill="{color}"/>')
    body = "\n  ".join(shapes)
    return (
        '<svg width="256" height="256" viewBox="0 0 256 256" '
        f'xmlns="http://www.w3.org/2000/svg">\n  {body}\n</svg>'
    )


def render_small(svg):
    return render_svg(svg, IMAGE_SIZE)


def main():
    program_start = time.perf_counter()
    random.seed(0)

    # One SVG per intermediate render: program p, after 1 shape, 2 shapes, ... 10 shapes.
    svgs = []
    for _ in range(NUM_PROGRAMS):
        for k in range(1, NUM_INTERMEDIATE + 1):
            svgs.append(make_svg(k))
    total = len(svgs)
    print(f"{NUM_PROGRAMS} programs x {NUM_INTERMEDIATE} renders = {total} images\n")

    # ---- 1. rendering (CPU) ----
    # Done before touching the GPU, so the worker processes start clean.
    start = time.perf_counter()
    images = []
    for svg in svgs:
        images.append(render_small(svg))
    render_single = time.perf_counter() - start

    workers = os.cpu_count()
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        images = list(pool.map(render_small, svgs, chunksize=16))
    render_pool = time.perf_counter() - start

    failed = sum(1 for image in images if image is None)
    print(f"render, one at a time:      {render_single:7.2f} s  ({1000 * render_single / total:.2f} ms each)")
    print(f"render, {workers} processes:       {render_pool:7.2f} s  ({1000 * render_pool / total:.2f} ms each)")
    print(f"failed renders: {failed}\n")

    # ---- 2. scoring (GPU) ----
    import torch
    from dreamsim import dreamsim

    device = "cuda"
    start = time.perf_counter()
    model, preprocess = dreamsim(pretrained=True, device=device)
    load_time = time.perf_counter() - start
    print(f"load DreamSim:              {load_time:7.2f} s")
    target = preprocess(render_small(make_svg(NUM_INTERMEDIATE))).to(device)

    # Preprocess = resize and turn into a tensor. This part runs on the CPU.
    start = time.perf_counter()
    tensors = []
    for image in images:
        tensors.append(preprocess(image))
    preprocess_time = time.perf_counter() - start

    with torch.no_grad():
        # Warm up: the first GPU call is always slow.
        model(target, tensors[0].to(device))
        torch.cuda.synchronize()

        start = time.perf_counter()
        for tensor in tensors:
            model(target, tensor.to(device)).item()
        torch.cuda.synchronize()
        score_single = time.perf_counter() - start

        start = time.perf_counter()
        distances = []
        for i in range(0, total, SCORE_BATCH):
            batch = torch.cat(tensors[i : i + SCORE_BATCH]).to(device)
            targets = target.expand(batch.shape[0], -1, -1, -1)
            distances += model(targets, batch).tolist()
        torch.cuda.synchronize()
        score_batched = time.perf_counter() - start

        # Same thing, but the target goes through DreamSim once instead of every time.
        start = time.perf_counter()
        target_embed = model.embed(target)
        distances_once = []
        for i in range(0, total, SCORE_BATCH):
            batch = torch.cat(tensors[i : i + SCORE_BATCH]).to(device)
            embeds = model.embed(batch)
            similarity = torch.nn.functional.cosine_similarity(target_embed, embeds, dim=-1)
            distances_once += (1 - similarity).tolist()
        torch.cuda.synchronize()
        score_once = time.perf_counter() - start

        # Same again, with half precision numbers on the GPU.
        start = time.perf_counter()
        distances_half = []
        with torch.autocast("cuda", dtype=torch.float16):
            target_embed = model.embed(target)
            for i in range(0, total, SCORE_BATCH):
                batch = torch.cat(tensors[i : i + SCORE_BATCH]).to(device)
                embeds = model.embed(batch)
                similarity = torch.nn.functional.cosine_similarity(target_embed.float(), embeds.float(), dim=-1)
                distances_half += (1 - similarity).tolist()
        torch.cuda.synchronize()
        score_half = time.perf_counter() - start

    diff_once = max(abs(a - b) for a, b in zip(distances, distances_once))
    diff_half = max(abs(a - b) for a, b in zip(distances, distances_half))

    print(f"preprocess (CPU):           {preprocess_time:7.2f} s  ({1000 * preprocess_time / total:.2f} ms each)")
    print(f"score, one at a time:       {score_single:7.2f} s  ({1000 * score_single / total:.2f} ms each)")
    print(f"score, batches of {SCORE_BATCH}:      {score_batched:7.2f} s  ({1000 * score_batched / total:.2f} ms each)")
    print(f"  + target embedded once:   {score_once:7.2f} s  ({1000 * score_once / total:.2f} ms each)  max difference {diff_once:.6f}")
    print(f"  + half precision:         {score_half:7.2f} s  ({1000 * score_half / total:.2f} ms each)  max difference {diff_half:.6f}\n")

    # ---- 3. generation ----
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
    start = time.perf_counter()
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": "Draw a detailed city skyline with many buildings. Reply with only SVG code",
            }
        ],
        max_tokens=GEN_MAX_TOKENS,
        n=NUM_PROGRAMS,
    )
    generation = time.perf_counter() - start
    tokens = response.usage.completion_tokens
    print(f"generate {NUM_PROGRAMS} programs:      {generation:7.2f} s  ({tokens} tokens, {tokens / generation:.0f} tokens/s)\n")

    # ---- summary ----
    slow = render_single + preprocess_time + score_single
    fast = render_pool + preprocess_time + score_once
    print("One training step with intermediate render rewards:")
    print(f"  generation:                     {generation:7.2f} s")
    print(f"  reward, one at a time:          {slow:7.2f} s  ({100 * slow / generation:.0f}% of generation)")
    print(f"  reward, pool + batched + once:  {fast:7.2f} s  ({100 * fast / generation:.0f}% of generation)")
    print(f"  final-only reward (1/{NUM_INTERMEDIATE} of the work): {slow / NUM_INTERMEDIATE:7.2f} s")

    program_time = time.perf_counter() - program_start
    print(f"\nwhole script: {program_time:.2f} s")


if __name__ == "__main__":
    main()