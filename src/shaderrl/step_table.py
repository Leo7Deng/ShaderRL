import glob
import json

# Prints the step time breakdown from the logs that train.py saves.
# Run after training: uv run python src/shaderrl/step_table.py

print(f"{'run':24} {'gen+train':>9} {'render':>7} {'score':>7} {'wait':>7} {'total':>7} {'reward':>7} {'renders':>7} {'skipped':>7}")
for path in sorted(glob.glob("results/train_*.jsonl")):
    name = path[len("results/train_") : -len(".jsonl")]
    rows = [json.loads(line) for line in open(path)]
    # The last line is TRL's summary of the whole run, not a step.
    # The first step is left out because it includes one-time GPU setup.
    rows = [row for row in rows if "step_time" in row][1:]

    def mean(key):
        return sum(row.get(key, 0.0) for row in rows) / len(rows)

    if "inter_max_diff" in rows[0]:
        # A checking run scores every intermediate render twice, so its times mean nothing.
        print(f"{name:24} largest score difference: {max(row['inter_max_diff'] for row in rows):.6f}")
        continue

    total = mean("step_time")
    render = mean("time/render") + mean("time/inter_render")
    score = mean("time/score") + mean("time/inter_score")
    # Streamed runs score during generation. What they add to the step is
    # only the wait for intermediate renders still queued when generation ends.
    wait = mean("time/inter_wait")
    reward = render + score + wait
    print(
        f"{name:24} {1000 * (total - reward):7.0f}ms {1000 * render:5.1f}ms {1000 * score:5.1f}ms {1000 * wait:5.1f}ms "
        f"{1000 * total:5.0f}ms {100 * reward / total:6.1f}% {mean('intermediate_renders'):7.1f} {mean('intermediate_skipped'):7.1f}"
    )
