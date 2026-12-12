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

## Reproducing the main results

Tables 1 and 2 of the report come from the step time grid: two models, 8 or
128 answers per step, and the four ways of scoring intermediate renders. The
logs of every run are already in `results/` (`train_g05b_*` and `train_g3b_*`),
so this prints the tables without rerunning anything:

    uv run python src/shaderrl/step_table.py

It prints every run in `results/`. The grid is the rows starting with `g05b_`
and `g3b_`. More about the runs is in `results/notes.txt`.

To rerun the grid you need 2x RTX 4090: the trainer on GPU 0, the vLLM server
on GPU 1. The grid in the report ran on a machine with a Xeon Gold 6338 CPU.
Start the server for the cell's model:

    CUDA_VISIBLE_DEVICES=1 uv run trl vllm-serve --model Qwen/Qwen2.5-0.5B-Instruct --dtype float32
    CUDA_VISIBLE_DEVICES=1 uv run trl vllm-serve --model Qwen/Qwen2.5-3B-Instruct --dtype float32

Then run the four modes of the cell, with its settings from the table below:

    CUDA_VISIBLE_DEVICES=0 uv run python src/shaderrl/train.py none vllm
    CUDA_VISIBLE_DEVICES=0 uv run python src/shaderrl/train.py single vllm
    CUDA_VISIBLE_DEVICES=0 uv run python src/shaderrl/train.py batched vllm
    CUDA_VISIBLE_DEVICES=0 uv run python src/shaderrl/train.py streamed

Every setting is an environment variable starting with `SHADERRL_`. All four
cells use `SHADERRL_SHAPES=8` and `SHADERRL_TOKENS=512`.

| Cell | `SHADERRL_NAME` | `SHADERRL_MODEL` | `SHADERRL_PROMPTS` | `SHADERRL_ANSWERS` | `SHADERRL_PARTS` | `SHADERRL_STEPS` |
|---|---|---|---|---|---|---|
| 0.5B, 8 answers | `g05b_8` | `Qwen/Qwen2.5-0.5B-Instruct` | 1 | 8 | 1 | 60 |
| 0.5B, 128 answers | `g05b_128` | `Qwen/Qwen2.5-0.5B-Instruct` | 8 | 16 | 1 | 30 |
| 3B, 8 answers | `g3b_8` | `Qwen/Qwen2.5-3B-Instruct` | 1 | 8 | 1 | 25 |
| 3B, 128 answers | `g3b_128` | `Qwen/Qwen2.5-3B-Instruct` | 8 | 16 | 2 | 12 |

`single` at 128 answers ran only 10 steps (0.5B) and 5 steps (3B). 3B with 128
answers trains in two parts of 64, since 128 do not fit in 48 GB. For example:

    SHADERRL_NAME=g3b_128 SHADERRL_MODEL=Qwen/Qwen2.5-3B-Instruct \
    SHADERRL_PROMPTS=8 SHADERRL_ANSWERS=16 SHADERRL_PARTS=2 SHADERRL_STEPS=12 \
    SHADERRL_SHAPES=8 SHADERRL_TOKENS=512 \
    CUDA_VISIBLE_DEVICES=0 uv run python src/shaderrl/train.py streamed

This writes `results/train_g3b_128_streamed.jsonl`, replacing the saved log.
