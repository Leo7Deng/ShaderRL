import json
import os
import random
import sys
import time

import torch
from datasets import Dataset
from peft import LoraConfig
from PIL import Image
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.grpo_trainer import GRPOTrainer

from shaderrl.intermediate import find_intermediate_renders
import shaderrl.credit
from shaderrl.credit import IntermediateGRPOTrainer
from shaderrl.render import render_many, render_svg
from shaderrl.reward import embed_images, score_images
from shaderrl.rollout import make_rollout

# How intermediate render rewards are computed. Can also be given on the command line.
#   none     final reward only (the baseline)
#   single   every intermediate render made and scored by itself
#   batched  all intermediate renders of a step made, then scored together
#   both     single and batched on the same answers, to compare their scores
#   streamed scored while the answers are still being generated (needs vllm)
INTERMEDIATE = sys.argv[1] if len(sys.argv) > 1 else "batched"

# Add "credit" on the command line to also learn from the intermediate render scores:
# each part of an answer is credited with how much it improved the picture.
# Without it the intermediate render scores are only measured.
PART_CREDIT = "credit" in sys.argv[2:]
if PART_CREDIT and INTERMEDIATE == "none":
    sys.exit("credit needs intermediate render scores, use single or batched")

# Add "vllm" on the command line to generate with a vLLM server on a second
# GPU. Without it TRL generates with the training model itself, which is slow.
# Start the server first:
#   CUDA_VISIBLE_DEVICES=1 uv run trl vllm-serve --model Qwen/Qwen2.5-0.5B-Instruct
USE_VLLM = "vllm" in sys.argv[2:] or INTERMEDIATE == "streamed"

# Add "check" to a streamed run to score the intermediate renders again after
# generation and log the largest difference. Costs time, so not for timing runs.
STREAM_CHECK = "check" in sys.argv[2:]



def setting(name, default):
    # Read a setting from the environment, for example SHADERRL_SEED=2.
    return type(default)(os.environ.get("SHADERRL_" + name, default))


MODEL = setting("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")  # the vLLM server must serve the same model
PORT = setting("PORT", 8000)  # where the vLLM server listens
SEED = setting("SEED", 42)
IS_CORRECTION = setting("IS", 0) == 1
# how much the per-token credit counts next to the final score (IR4RL uses 10)
shaderrl.credit.PROCESS_WEIGHT = setting("WEIGHT", 10.0)
SHAPES_PER_SCENE = setting("SHAPES", 3)
PROMPTS_PER_STEP = setting("PROMPTS", 1)
ANSWERS_PER_PROMPT = setting("ANSWERS", 8)
MAX_TOKENS = setting("TOKENS", 256)
NUM_STEPS = setting("STEPS", 100)
# Train on the answers of one step in this many parts, for when they do not
# fit in GPU memory together. They are still generated and scored together.
TRAIN_PARTS = setting("PARTS", 1)

IMAGE_SIZE = 224
COLORS = ["red", "blue", "green", "orange"]
SHAPES = ["circle", "square", "triangle"]
NUM_SCENES = 12


def target_svg(scene):
    # The shapes sit in a row, each in its own slot of the 256 wide picture.
    slot = 256 / len(scene)
    r = 0.35 * slot
    body = ""
    for i, (color, shape) in enumerate(scene):
        cx = slot * (i + 0.5)
        if shape == "circle":
            body += f'<circle cx="{cx:.0f}" cy="128" r="{r:.0f}" fill="{color}"/>'
        elif shape == "square":
            body += f'<rect x="{cx - r:.0f}" y="{128 - r:.0f}" width="{2 * r:.0f}" height="{2 * r:.0f}" fill="{color}"/>'
        else:
            body += f'<polygon points="{cx:.0f},{128 - r:.0f} {cx + r:.0f},{128 + r:.0f} {cx - r:.0f},{128 + r:.0f}" fill="{color}"/>'
    return (
        '<svg width="256" height="256" viewBox="0 0 256 256" '
        f'xmlns="http://www.w3.org/2000/svg">{body}</svg>'
    )


# A fixed set of random scenes. Several shapes per scene, so an answer
# has several intermediate renders. The seed keeps the scenes the same in every run.
rng = random.Random(0)
names = []
target_images = []
for _ in range(NUM_SCENES):
    scene = [(rng.choice(COLORS), rng.choice(SHAPES)) for _ in range(SHAPES_PER_SCENE)]
    names.append(", ".join(f"a {color} {shape}" for color, shape in scene))
    target_images.append(render_svg(target_svg(scene), IMAGE_SIZE))

# One target picture per prompt, run through DreamSim once at startup.
all_embeds = embed_images(target_images)
target_embeds = {}
for i in range(len(names)):
    target_embeds[names[i]] = all_embeds[i]

# What an empty picture scores against each target. The first part of an
# answer is credited with its improvement over this.
blank = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), "white")
blank_scores = {}
for n, s in zip(names, score_images([blank] * len(names), all_embeds)):
    blank_scores[n] = s

prompts = []
prompt_targets = {}  # the streaming rollout only sees the prompt, so it looks targets up by its text
for name in names:
    text = f"Draw these shapes in a row from left to right: {name}. Reply with only SVG code"
    prompts.append([{"role": "user", "content": text}])
    prompt_targets[text] = target_embeds[name]
dataset = Dataset.from_dict({"prompt": prompts * 50, "name": names * 50})


def score_intermediate_single(svgs, targets):
    render_time = 0.0
    score_time = 0.0
    scores = []
    for svg, target in zip(svgs, targets):
        start = time.perf_counter()
        image = render_many([svg], IMAGE_SIZE)[0]
        render_time += time.perf_counter() - start

        start = time.perf_counter()
        scores += score_images([image], target[None])  # [None] makes it a batch of one
        torch.cuda.synchronize()
        score_time += time.perf_counter() - start
    return scores, render_time, score_time


def score_intermediate_batched(svgs, targets):
    if len(svgs) == 0:
        return [], 0.0, 0.0
    start = time.perf_counter()
    images = render_many(svgs, IMAGE_SIZE)
    render_time = time.perf_counter() - start

    start = time.perf_counter()
    scores = score_images(images, torch.stack(targets))
    torch.cuda.synchronize()
    score_time = time.perf_counter() - start
    return scores, render_time, score_time


def score_stream_batch(svgs, targets):
    # What the reward service calls for each batch during generation.
    scores, _, _ = score_intermediate_batched(svgs, targets)
    return scores


def render_reward(completions, name, **kwargs):
    start = time.perf_counter()
    images = render_many([c[0]["content"] for c in completions], IMAGE_SIZE)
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

    if INTERMEDIATE == "none":
        return scores

    # Intermediate render scores are only measured here. The trainer still gets
    # the final scores and nothing else.
    svgs = []
    targets = []
    owners = []  # which answer each intermediate render came from
    for i, (c, n) in enumerate(zip(completions, name)):
        for _, svg in find_intermediate_renders(c[0]["content"]):
            svgs.append(svg)
            targets.append(target_embeds[n])
            owners.append(i)

    if INTERMEDIATE == "streamed":
        # Already scored during generation. A skipped intermediate render has None.
        per_answer = kwargs["render_scores"]
        if STREAM_CHECK and log_metric is not None:
            after_scores, _, _ = score_intermediate_batched(svgs, targets)
            stream_scores = [s for answer in per_answer for s in answer]
            if len(stream_scores) != len(after_scores):
                log_metric("inter_count_mismatch", 1.0)
            else:
                diffs = [abs(a - b) for a, b in zip(stream_scores, after_scores) if a is not None]
                log_metric("inter_max_diff", max(diffs, default=0.0))
    else:
        if INTERMEDIATE == "single":
            inter_scores, inter_render_time, inter_score_time = score_intermediate_single(svgs, targets)
        else:
            inter_scores, inter_render_time, inter_score_time = score_intermediate_batched(svgs, targets)
        per_answer = [[] for _ in completions]
        for i, s in zip(owners, inter_scores):
            per_answer[i].append(s)

        if log_metric is not None:
            log_metric("time/inter_render", inter_render_time)
            log_metric("time/inter_score", inter_score_time)
            log_metric("intermediate_renders", len(svgs))
            if INTERMEDIATE == "both":
                single_scores, _, _ = score_intermediate_single(svgs, targets)
                diffs = [abs(a - b) for a, b in zip(single_scores, inter_scores)]
                log_metric("inter_max_diff", max(diffs, default=0.0))

    if PART_CREDIT:
        # Hand the scores to the trainer, which turns them into per-token credit.
        trainer.answer_scores = [(blank_scores[name[i]], per_answer[i]) for i in range(len(completions))]
    return scores


RUN_NAME = INTERMEDIATE
for flag in sys.argv[2:]:
    RUN_NAME += "_" + flag
# SHADERRL_NAME=big gives results/train_big_<run>.jsonl, to keep experiments apart.
if "SHADERRL_NAME" in os.environ:
    RUN_NAME = os.environ["SHADERRL_NAME"] + "_" + RUN_NAME

args = GRPOConfig(
    output_dir=f"runs/{RUN_NAME}",
    per_device_train_batch_size=PROMPTS_PER_STEP * ANSWERS_PER_PROMPT // TRAIN_PARTS,
    gradient_accumulation_steps=TRAIN_PARTS,
    num_generations=ANSWERS_PER_PROMPT,
    max_completion_length=MAX_TOKENS,
    max_steps=NUM_STEPS,
    seed=SEED,
    logging_steps=1,
    learning_rate=1e-4,
    save_strategy="no",
    report_to="none",
    use_vllm=USE_VLLM,
    vllm_mode="server",
    vllm_server_port=PORT,
    # the port for sending new weights to the server. Each run needs its own,
    # or two runs on one machine collide
    vllm_group_port=51216 + PORT - 8000,
    # TRL reweights answers by how differently the server and the trainer rate
    # them. The two disagree a little even with the same weights, and over a
    # long answer that adds up and drowns the learning signal, so it is off.
    vllm_importance_sampling_correction=IS_CORRECTION,
)

trainer_class = IntermediateGRPOTrainer if PART_CREDIT else GRPOTrainer
rollout_func = None
if INTERMEDIATE == "streamed":
    rollout_func = make_rollout(score_stream_batch, prompt_targets, PORT)

trainer = trainer_class(
    model=MODEL,
    reward_funcs=render_reward,
    rollout_func=rollout_func,
    args=args,
    train_dataset=dataset,
    peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM"),
)
trainer.train()

# One line per step: TRL's own numbers plus everything from log_metric.
with open(f"results/train_{RUN_NAME}.jsonl", "w") as f:
    for row in trainer.state.log_history:
        f.write(json.dumps(row) + "\n")
