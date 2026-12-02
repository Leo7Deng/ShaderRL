import glob
import json

# Prints the step time breakdown from the logs that train.py saves.
# Run after training: uv run python src/shaderrl/step_table.py

print(f"{'run':20} {'gen+train':>9} {'render':>7} {'score':>7} {'wait':>7} {'total':>7} {'reward':>7} {'ckpts':>6} {'skipped':>7}")
for path in sorted(glob.glob("results/train_*.jsonl")):
    name = path[len("results/train_") : -len(".jsonl")]
    rows = [json.loads(line) for line in open(path)]
    # The last line is TRL's summary of the whole run, not a step.
    # The first step is left out because it includes one-time GPU setup.
    rows = [row for row in rows if "step_time" in row][1:]

    def mean(key):
        return sum(row.get(key, 0.0) for row in rows) / len(rows)

    if "ckpt_max_diff" in rows[0]:
        # A checking run scores every checkpoint twice, so its times mean nothing.
        print(f"{name:20} largest score difference: {max(row['ckpt_max_diff'] for row in rows):.6f}")
        continue

    total = mean("step_time")
    render = mean("time/render") + mean("time/ckpt_render")
    score = mean("time/score") + mean("time/ckpt_score")
    # Streamed runs score during generation. What they add to the step is
    # only the wait for checkpoints still queued when generation ends.
    wait = mean("time/ckpt_wait")
    reward = render + score + wait
    print(
        f"{name:20} {1000 * (total - reward):7.0f}ms {1000 * render:5.1f}ms {1000 * score:5.1f}ms {1000 * wait:5.1f}ms "
        f"{1000 * total:5.0f}ms {100 * reward / total:6.1f}% {mean('checkpoints'):6.1f} {mean('checkpoints_skipped'):7.1f}"
    )
