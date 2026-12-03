import queue
import threading
import time

MAX_BATCH = 64  # most intermediate renders scored in one score_batch call
# More than this waiting means we are behind and start skipping. It has to be
# well above the number of answers per step, because many answers finish a
# shape at about the same moment.
MAX_WAITING = 512

jobs = queue.Queue()  # submit() puts intermediate renders in, the worker takes them out
thread = None
results = {}
stats = {}
error = None


def start(score_batch):
    """Start the background thread. score_batch(svgs, targets) returns one score per svg."""
    global jobs, thread, results, stats, error
    jobs = queue.Queue()
    results = {}
    stats = {"scored": 0, "skipped": 0, "batches": 0, "seconds": 0.0}
    error = None
    # daemon: if the main program crashes, this thread does not keep it alive
    thread = threading.Thread(target=worker, args=(score_batch,), daemon=True)
    thread.start()


def submit(answer, svg, target, final=False):
    """Hand one intermediate render of one answer to the worker. Returns right away."""
    jobs.put((answer, svg, target, final))


def finish():
    """Wait until every intermediate render is scored or skipped, then stop the thread.

    Returns (results, stats). results[answer] has one entry per submitted
    intermediate render, in order: its score, or None if it was skipped.
    """
    jobs.put(None)  # None tells the worker that nothing more is coming
    thread.join()
    if error is not None:
        raise error
    return results, stats


def worker(score_batch):
    # Only this thread touches results and stats while it runs, and finish()
    # reads them after the thread has ended, so they need no lock.
    global error
    waiting = []  # (answer, position in results[answer], svg, target, final)
    stopping = False
    try:
        while len(waiting) > 0 or not stopping:
            new_jobs = []
            if len(waiting) == 0:
                new_jobs.append(jobs.get())  # nothing to do, sleep until a job arrives
            while not jobs.empty():
                new_jobs.append(jobs.get())

            for job in new_jobs:
                if job is None:
                    stopping = True
                    continue
                answer, svg, target, final = job
                if answer not in results:
                    results[answer] = []
                # The place is reserved now, so the order stays right whatever
                # happens later. A skipped intermediate render simply keeps its None.
                results[answer].append(None)
                waiting.append((answer, len(results[answer]) - 1, svg, target, final))

            # Behind: drop the oldest intermediate renders, but never a final one.
            too_many = len(waiting) - MAX_WAITING
            kept = []
            for item in waiting:
                if too_many > 0 and not item[4]:
                    too_many -= 1
                    stats["skipped"] += 1
                else:
                    kept.append(item)
            waiting = kept

            batch = waiting[:MAX_BATCH]
            waiting = waiting[MAX_BATCH:]
            if len(batch) == 0:
                continue
            start_time = time.perf_counter()
            scores = score_batch([item[2] for item in batch], [item[3] for item in batch])
            stats["seconds"] += time.perf_counter() - start_time
            if len(scores) != len(batch):
                raise ValueError(f"score_batch returned {len(scores)} scores for {len(batch)} intermediate renders")
            for item, score in zip(batch, scores):
                results[item[0]][item[1]] = score
            stats["scored"] += len(batch)
            stats["batches"] += 1
    except Exception as e:
        error = e  # finish() raises it in the main thread
