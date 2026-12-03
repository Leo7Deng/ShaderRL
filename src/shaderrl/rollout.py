import json
import threading
import time

import requests

from shaderrl import reward_service
from shaderrl.intermediate import find_intermediate_renders


def stream_group(first, count, prompt_ids, target, trainer, port, outputs):
    """Generate all answers to one prompt, reading tokens as the server produces them.

    first, count  the group is answers first, first + 1, ... (count of them)
    Every time a new shape is finished, its partial SVG goes to the reward
    service, which scores it while the rest of the answers are still coming.
    """
    tokenizer = trainer.processing_class
    body = {
        "request_id": f"shaderrl-{first}-{time.time_ns()}",
        "model": trainer.vllm_generation.vllm_client.model,
        "token_ids": prompt_ids,
        "stream": True,
        "sampling_params": {
            "n": count,
            "max_tokens": trainer.max_completion_length,
            "temperature": trainer.temperature,
            # Say these out loud. Left out, the server falls back to the model's
            # own defaults (top_p 0.8, top_k 20 for Qwen), and the trainer would
            # then be learning from answers sampled a different way than it thinks.
            "top_p": trainer.vllm_generation.top_p,
            "top_k": trainer.vllm_generation.top_k,
            "repetition_penalty": trainer.vllm_generation.repetition_penalty,
            "logprobs": 0,  # only the logprob of the token that was picked
            "output_kind": 1,  # each message holds only the new tokens
        },
    }
    response = requests.post(f"http://localhost:{port}/inference/v1/generate", json=body, stream=True)
    response.raise_for_status()

    tokens = [[] for _ in range(count)]
    logprobs = [[] for _ in range(count)]
    submitted = [0] * count  # how many intermediate renders of each answer went to the service
    for line in response.iter_lines():
        # The stream is lines of "data: {json}", ending with "data: [DONE]".
        if not line.startswith(b"data: {"):
            continue
        for choice in json.loads(line[len(b"data: ") :])["choices"]:
            k = choice["index"]  # which answer of the group these tokens belong to
            new_tokens = choice["token_ids"]
            tokens[k] += new_tokens
            logprobs[k] += [entry["logprob"] for entry in choice["logprobs"]["content"]]

            # Looking for finished shapes means decoding the whole answer so far.
            # A shape can only have finished if a tag was just closed, so skip
            # the work unless the new tokens contain ">". Without this check
            # the reading threads keep Python so busy that scoring falls behind.
            if ">" not in tokenizer.decode(new_tokens):
                continue
            # The intermediate renders of the text so far are the first ones
            # of the full text, so anything past `submitted` is new.
            text = tokenizer.decode(tokens[k], skip_special_tokens=True)
            renders = find_intermediate_renders(text)
            for _, svg in renders[submitted[k] :]:
                reward_service.submit(first + k, svg, target)
            submitted[k] = len(renders)

    for k in range(count):
        outputs[first + k] = (tokens[k], logprobs[k])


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

        # TRL repeats each prompt once per answer, so the answers to one prompt
        # sit next to each other. One request and one thread per prompt. A
        # thread spends its time waiting for the server.
        count = trainer.num_generations
        outputs = [None] * len(prompts)
        threads = []
        for first in range(0, len(prompts), count):
            target = targets[prompts[first][-1]["content"]]
            thread = threading.Thread(
                target=stream_group, args=(first, count, prompt_ids[first], target, trainer, port, outputs)
            )
            thread.start()
            threads.append(thread)
        for thread in threads:
            thread.join()
        generate_time = time.perf_counter() - start

        # Generation is over. Wait for the intermediate renders that are still queued.
        start = time.perf_counter()
        scores, counts = reward_service.finish()
        wait_time = time.perf_counter() - start

        metrics = trainer._metrics["train"]
        metrics["time/generate"].append(generate_time)
        metrics["time/inter_wait"].append(wait_time)
        metrics["time/inter_score_total"].append(counts["seconds"])
        metrics["intermediate_renders"].append(counts["scored"] + counts["skipped"])
        metrics["intermediate_skipped"].append(counts["skipped"])
        return {
            "prompt_ids": prompt_ids,
            "completion_ids": [tokens for tokens, _ in outputs],
            "logprobs": [logprobs for _, logprobs in outputs],
            # extra fields are handed to the reward function, one entry per answer
            "render_scores": [scores.get(answer, []) for answer in range(len(prompts))],
        }

    return rollout
