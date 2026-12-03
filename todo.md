# ShaderRL todo

Deadline: Dec 6 (confirm this date)

## Done

- [x] WSL2, GPU, SSH, editor, uv project
- [x] vLLM server: plain and streaming requests
- [x] Stock TRL GRPO run with a fake reward
- [x] `render_svg`: extract SVG, render, return None on failure

## Now: real reward (Nov 18 to 20)

- [x] Renderer: white background
- [ ] Renderer: drawings without a `viewBox` fill the image
- [ ] Renderer: decide what happens to non-square SVGs
- [ ] Renderer: tests in `tests/test_render.py`
- [x] `similarity(image_a, image_b)` with DreamSim, model loaded once
- [ ] Hand check: same image, similar image, different image, broken SVG
- [x] Time 1,000 renders and 1,000 scores (one at a time, then batched)
- [x] Compare reward time to generation time for the same number of programs
- [x] Reward function for TRL: render, score against target, 0 if render fails
- [x] Baseline training run with the real reward, final score only

## Read this week

- [x] IR4RL method and implementation sections: when do they compute intermediate rewards, and do they report the time cost?
- [x] TRL `grpo_trainer.py`: where it generates, where it calls rewards, where it computes advantages
- [x] TRL `rollout_func`: what it receives and must return
- [ ] GRPO section of the DeepSeekMath paper

## Intermediate renders after generation (Nov 21 to 23)

- [x] Intermediate render detector on finished text: full SVG in, list of patched partial SVGs out
- [x] Tests for the detector
- [x] Variant 1: score every intermediate render one at a time after generation
- [x] Per-step timers: generation, rendering, scoring, training, written to a file
- [x] Variant 2: batched scoring after generation

## Streaming (Nov 24 to 27)

- [x] Streaming rollout function against a plain vLLM server
- [x] Request token ids and logprobs in the stream
- [x] Intermediate render detector on arriving text
- [x] Reward service: queue, batches, skip when behind
- [x] Check streamed rewards match the after-generation ones (a few differ by up to 0.01, see results/notes.txt)
- [x] Variant 4: streamed
- [ ] Variant 3: overlapped with the next step (drop if short on time)

## Training on intermediate render rewards (Nov 28 to 30)

- [x] Trainer subclass: credit each part with its improvement, plus the final score
- [ ] Pick the image-to-SVG dataset, hold out a test set
- [ ] Switch to the vision model with LoRA
- [ ] Pin versions, `uv sync` works on a clean machine

## Rented runs (Dec 1 to 3)

- [x] Price a two-GPU machine and check it against the budget
- [x] Four-way timing comparison
- [ ] Final-only versus intermediate render rewards at equal GPU-hours
- [ ] Compile rate, similarity to target, pass@k on held-out images

## Report (Dec 4 to 6)

- [ ] Step time breakdown table and figure
- [ ] Learning results
- [ ] Write-up

## Only if everything above is done

- [ ] GLSL rendering and intermediate renders for shaders
- [x] Larger model for a final run (timing only, Qwen2.5-3B)