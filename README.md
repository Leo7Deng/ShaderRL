# ShaderRL

Class project for CS 592 (ML System Co-Design): scoring partial programs during
generation for render-based reinforcement learning, built on Hugging Face TRL.

A model writes SVG code that should draw a target picture. The reward comes from
rendering the code and comparing it to the target with DreamSim. Following IR4RL,
partial programs are also rendered and scored while they are written. These are
the intermediate renders. TRL only scores finished answers, so this project adds
a way to score intermediate renders while the answers are still being generated.

## Pieces

| File | What it does |
|---|---|
| `src/shaderrl/render.py` | SVG text to image |
| `src/shaderrl/reward.py` | DreamSim scores |
| `src/shaderrl/intermediate.py` | finds the points in an SVG where a partial program can be drawn |
| `src/shaderrl/rollout.py` | reads tokens from a vLLM server as they are generated (TRL's `rollout_func` hook) |
| `src/shaderrl/reward_service.py` | background thread that scores intermediate renders in batches |
| `src/shaderrl/credit.py` | trainer subclass that turns the scores into per-token credit (IR4RL's rule) |
| `src/shaderrl/train.py` | the training script, all variants |
| `src/shaderrl/step_table.py` | prints the step time breakdown from the saved logs |

## Setup

    sudo apt install libcairo2
    uv sync
    uv run pytest

Always run from the project root. DreamSim caches its weights in `./models`.

## Running

    uv run python src/shaderrl/train.py MODE [vllm] [credit] [check]

| Mode | Intermediate renders are |
|---|---|
| `none` | not computed (final reward only) |
| `single` | rendered and scored one at a time after generation |
| `batched` | rendered and scored together after generation |
| `both` | scored both ways, to compare the scores |
| `streamed` | scored while the answers are still being generated |

- `vllm` generates with a vLLM server (much faster). `streamed` always uses it.
- `credit` trains on the intermediate render scores. Without it they are only measured.
- `check` (with `streamed`) scores everything again after generation and logs the largest difference.

Start the server before a `vllm` or `streamed` run, on a second GPU if there is one:

    CUDA_VISIBLE_DEVICES=1 uv run trl vllm-serve --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32

To put the server and the trainer on the same GPU, set `NCCL_MULTI_RANK_GPU_ENABLE=1`
for both.

Other settings are read from the environment, for example `SHADERRL_SEED=2`.
The full list is near the top of `train.py`.

Each run writes one line per step to `results/train_<name>.jsonl`. Then:

    uv run python src/shaderrl/step_table.py
