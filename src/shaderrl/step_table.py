import json

# Prints the step time breakdown from the logs that train.py saves.
# Run after training: uv run python src/shaderrl/step_table.py

MODES = ["none", "single", "batched"]

print(f"{'mode':8} {'gen+train':>9} {'render':>7} {'score':>7} {'total':>7} {'reward':>7} {'ckpts':>6}")
for mode in MODES:
    try:
        lines = open(f"results/train_{mode}.jsonl").read().splitlines()
    except FileNotFoundError:
        continue
    rows = [json.loads(line) for line in lines]
    # The last line is TRL's summary of the whole run, not a step.
    # The first step is left out because it includes one-time GPU setup.
    rows = [row for row in rows if "step_time" in row][1:]

    def mean(key):
        return sum(row.get(key, 0.0) for row in rows) / len(rows)

    total = mean("step_time")
    render = mean("time/render") + mean("time/ckpt_render")
    score = mean("time/score") + mean("time/ckpt_score")
    reward = render + score
    print(
        f"{mode:8} {1000 * (total - reward):7.0f}ms {1000 * render:5.1f}ms {1000 * score:5.1f}ms "
        f"{1000 * total:5.0f}ms {100 * reward / total:6.1f}% {mean('checkpoints'):6.1f}"
    )

# The "both" run scores every checkpoint both ways, so its times mean nothing.
# It is only there for the difference between the two ways.
try:
    rows = [json.loads(line) for line in open("results/train_both.jsonl")]
    diffs = [row["ckpt_max_diff"] for row in rows if "ckpt_max_diff" in row]
    print(f"\nlargest single vs batched score difference: {max(diffs):.6f}")
except FileNotFoundError:
    pass
