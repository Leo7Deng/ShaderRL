import time

import torch
from datasets import Dataset
from peft import LoraConfig
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.grpo_trainer import GRPOTrainer

from shaderrl.render import render_svg
from shaderrl.reward import embed_images, score_images

IMAGE_SIZE = 224
COLORS = ["red", "blue", "green", "orange"]
SHAPES = ["circle", "square", "triangle"]


def target_svg(color, shape):
    if shape == "circle":
        body = f'<circle cx="128" cy="128" r="80" fill="{color}"/>'
    elif shape == "square":
        body = f'<rect x="48" y="48" width="160" height="160" fill="{color}"/>'
    else:
        body = f'<polygon points="128,40 216,208 40,208" fill="{color}"/>'
    return (
        '<svg width="256" height="256" viewBox="0 0 256 256" '
        f'xmlns="http://www.w3.org/2000/svg">{body}</svg>'
    )


# One target picture per prompt, run through DreamSim once at startup.
names = []
target_images = []
for color in COLORS:
    for shape in SHAPES:
        names.append(f"{color} {shape}")
        target_images.append(render_svg(target_svg(color, shape), IMAGE_SIZE))

all_embeds = embed_images(target_images)
target_embeds = {}
for i in range(len(names)):
    target_embeds[names[i]] = all_embeds[i]

prompts = []
for name in names:
    prompts.append(
        [{"role": "user", "content": f"Draw a {name}. Reply with only SVG code"}]
    )
dataset = Dataset.from_dict({"prompt": prompts * 50, "name": names * 50})


def render_reward(completions, name, **kwargs):
    start = time.perf_counter()
    images = []
    for c in completions:
        images.append(render_svg(c[0]["content"], IMAGE_SIZE))
    render_time = time.perf_counter() - start

    start = time.perf_counter()
    targets = torch.stack([target_embeds[n] for n in name])
    scores = score_images(images, targets)
    torch.cuda.synchronize()
    score_time = time.perf_counter() - start

    failed = sum(1 for image in images if image is None)
    log_metric = kwargs.get("log_metric")
    if log_metric is not None:
        log_metric("time/render", render_time)
        log_metric("time/score", score_time)
        log_metric("render_failed", failed / len(images))
    return scores


args = GRPOConfig(
    output_dir="runs/final_only",
    per_device_train_batch_size=8,
    num_generations=8,  # 8 answers per prompt
    max_completion_length=256,
    max_steps=100,
    logging_steps=1,
    learning_rate=1e-4,
    save_strategy="no",
    report_to="none",
)

trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-0.5B-Instruct",
    reward_funcs=render_reward,
    args=args,
    train_dataset=dataset,
    peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM"),
)
trainer.train()