import json
import threading
import time

import requests

from shaderrl import reward_service
from shaderrl.checkpoints import find_checkpoints


def stream_answer(answer, prompt_ids, target, trainer, port, outputs):
    """Generate one answer, reading tokens as the server produces them.

    Every time a new shape is finished, its partial SVG goes to the reward
    service, which scores it while the rest of the answer is still coming.
    """
    tokenizer = trainer.processing_class
    body = {
        "request_id": f"shaderrl-{answer}-{time.time_ns()}",
        "model": trainer.vllm_generation.vllm_client.model,
        "token_ids": prompt_ids,
        "stream": True,
        "sampling_params": {
            "n": 1,
            "max_tokens": trainer.max_completion_length,
            "temperature": trainer.temperature,
            "logprobs": 0,  # only the logprob of the token that was picked
            "output_kind": 1,  # each message holds only the new tokens
        },
    }
    response = requests.post(f"http://localhost:{port}/inference/v1/generate", json=body, stream=True)
    response.raise_for_status()

    tokens = []
    logprobs = []
    submitted = 0  # how many checkpoints of this answer went to the service
    for line in response.iter_lines():
        # The stream is lines of "data: {json}", ending with "data: [DONE]".
        if not line.startswith(b"data: {"):
            continue
        choice = json.loads(line[len(b"data: ") :])["choices"][0]
        tokens += choice["token_ids"]
        logprobs += [entry["logprob"] for entry in choice["logprobs"]["content"]]

        # find_checkpoints on the text so far gives the first checkpoints of
        # the full text, so anything past `submitted` is new.
        text = tokenizer.decode(tokens, skip_special_tokens=True)
        checkpoints = find_checkpoints(text)
        for _, svg in checkpoints[submitted:]:
            reward_service.submit(answer, svg, target)
        submitted = len(checkpoints)

    outputs[answer] = (tokens, logprobs)


def make_rollout(score_batch, targets, port):
    """Build the function TRL calls to generate answers (its rollout_func hook).

    score_batch  scores a list of partial SVGs against a list of targets
    targets      the target for each prompt, looked up by the prompt text
    port         where the vLLM server listens
    """

    def rollout(prompts, trainer):
        start = time.perf_counter()
        prompt_ids, _, _ = trainer._tokenize_prompts(prompts)
        reward_service.start(score_batch)

        # One thread per answer. A thread spends its time waiting for the
        # server, so they do not get in each other's way.
        outputs = [None] * len(prompts)
        threads = []
        for answer in range(len(prompts)):
            target = targets[prompts[answer][-1]["content"]]
            thread = threading.Thread(
                target=stream_answer, args=(answer, prompt_ids[answer], target, trainer, port, outputs)
            )
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
        generate_time = time.perf_counter() - start

        # Generation is over. Wait for the checkpoints that are still queued.
        start = time.perf_counter()
        scores, counts = reward_service.finish()
        wait_time = time.perf_counter() - start

        metrics = trainer._metrics["train"]
        metrics["time/generate"].append(generate_time)
        metrics["time/ckpt_wait"].append(wait_time)
        metrics["time/ckpt_score_total"].append(counts["seconds"])
        metrics["checkpoints"].append(counts["scored"] + counts["skipped"])
        metrics["checkpoints_skipped"].append(counts["skipped"])
        return {
            "prompt_ids": prompt_ids,
            "completion_ids": [tokens for tokens, _ in outputs],
            "logprobs": [logprobs for _, logprobs in outputs],
            # extra fields are handed to the reward function, one entry per answer
            "checkpoint_scores": [scores.get(answer, []) for answer in range(len(prompts))],
        }

    return rollout
