"""Batch visual requests while each scan keeps its own cache transaction."""

from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, TimeoutError
from queue import Empty, SimpleQueue
from threading import Event

from .ocr_judge import JudgeError, VisualJudge


class QueuedVisualJudge(VisualJudge):
    """Expose the normal reader and comparer to independent scan threads."""

    def __init__(self, requests, closing):
        self.requests = requests
        self.closing = closing

    def _generate(self, images, prompt):
        response = Future()
        self.requests.put(((images, prompt), response))
        while not self.closing.is_set():
            try:
                return response.result(timeout=0.2)
            except TimeoutError:
                continue
        raise CancelledError


def _answer(backend, inputs):
    try:
        results = backend.generate_batch(inputs)
        if len(results) != len(inputs):
            raise JudgeError("incomplete_visual_batch")
        return results
    except JudgeError as error:
        if len(inputs) == 1:
            return [error]
    middle = len(inputs) // 2
    return _answer(backend, inputs[:middle]) + _answer(backend, inputs[middle:])


def run_visual_batches(settings, batch_size, task):
    requests, closing = SimpleQueue(), Event()
    proxy = QueuedVisualJudge(requests, closing)
    backend, unavailable = None, None
    with ThreadPoolExecutor(max_workers=batch_size) as executor:
        tasks = [executor.submit(task, proxy, index) for index in range(batch_size)]
        try:
            while not all(job.done() for job in tasks):
                try:
                    batch = [requests.get(timeout=0.1)]
                except Empty:
                    continue
                for _ in range(batch_size - 1):
                    try:
                        batch.append(requests.get(timeout=0.03))
                    except Empty:
                        break
                if backend is None and unavailable is None:
                    try:
                        backend = VisualJudge(settings)
                    except JudgeError as error:
                        unavailable = error
                inputs, responses = zip(*batch, strict=True)
                outcomes = [unavailable] * len(batch) if unavailable else _answer(backend, list(inputs))
                for response, outcome in zip(responses, outcomes, strict=True):
                    if isinstance(outcome, JudgeError):
                        response.set_exception(outcome)
                    else:
                        response.set_result(outcome)
        finally:
            closing.set()
        for job in tasks:
            job.result()
