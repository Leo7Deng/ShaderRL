# ShaderRL todo

Deadline: Dec 6 (confirm this date)

## Done

- [x] WSL2, GPU, SSH, editor, uv project
- [x] vLLM server: plain and streaming requests
- [x] Stock TRL GRPO run with a fake reward
- [x] `render_svg`: extract SVG, render, return None on failure

## Now: real reward (Nov 18 to 20)

- [ ] Renderer: white background
- [ ] Renderer: drawings without a `viewBox` fill the image
- [ ] Renderer: decide what happens to non-square SVGs
- [ ] Renderer: tests in `tests/test_render.py`
- [ ] `similarity(image_a, image_b)` with DreamSim, model loaded once
- [ ] Hand check: same image, similar image, different image, broken SVG
- [ ] Time 1,000 renders and 1,000 scores (one at a time, then batched)
- [ ] Compare reward time to generation time for the same number of programs
- [ ] Reward function for TRL: render, score against target, 0 if render fails
- [ ] Baseline training run with the real reward, final score only

## Read this week

- [ ] IR4RL method and implementation sections: when do they compute intermediate rewards, and do they report the time cost?
- [ ] TRL `grpo_trainer.py`: where it generates, where it calls rewards, where it computes advantages
- [ ] TRL `rollout_func`: what it receives and must return
- [ ] GRPO section of the DeepSeekMath paper

## Intermediate renders after generation (Nov 21 to 23)

- [ ] Intermediate render detector on finished text: full SVG in, list of patched partial SVGs out
- [ ] Tests for the detector
- [ ] Variant 1: score every intermediate render one at a time after generation
- [ ] Per-step timers: generation, rendering, scoring, training, written to a file
- [ ] Variant 2: batched scoring after generation

## Streaming (Nov 24 to 27)

- [ ] Streaming rollout function against a plain vLLM server
- [ ] Request token ids and logprobs in the stream
- [ ] Intermediate render detector on arriving text
- [ ] Reward service: queue, batches, skip when behind
- [ ] Check streamed rewards exactly match the after-generation ones
- [ ] Variant 4: streamed
- [ ] Variant 3: overlapped with the next step (drop if short on time)

## Training on intermediate render rewards (Nov 28 to 30)

- [ ] Trainer subclass: credit each part with its improvement, plus the final score
- [ ] Pick the image-to-SVG dataset, hold out a test set
- [ ] Switch to the vision model with LoRA
- [ ] Pin versions, `uv sync` works on a clean machine

## Rented runs (Dec 1 to 3)

- [ ] Price a two-GPU machine and check it against the budget
- [ ] Four-way timing comparison
- [ ] Final-only versus intermediate render rewards at equal GPU-hours
- [ ] Compile rate, similarity to target, pass@k on held-out images

## Report (Dec 4 to 6)

- [ ] Step time breakdown table and figure
- [ ] Learning results
- [ ] Write-up

## Only if everything above is done

- [ ] GLSL rendering and intermediate renders for shaders
- [ ] Larger model for a final run