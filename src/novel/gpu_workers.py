"""Run independent verification partitions on the visible CUDA devices."""

import multiprocessing

from .book import BookError


def _run_on_device(target, arguments, index: int, count: int) -> None:
    import torch

    torch.cuda.set_device(index)
    target(*arguments, index, count)


def run_gpu_workers(target, arguments: tuple, *, device: str, count: int) -> None:
    if device != "cuda":
        raise BookError("Multiple verification workers require --device cuda.")
    try:
        import torch
    except ImportError:
        raise BookError("Install CUDA-enabled PyTorch for parallel verification.") from None
    available = torch.cuda.device_count()
    if count > available:
        raise BookError(f"Requested {count} workers with {available} visible CUDA devices.")
    context = multiprocessing.get_context("spawn")
    workers = [context.Process(target=_run_on_device, args=(target, arguments, index, count))
               for index in range(count)]
    started = []
    try:
        for worker in workers:
            worker.start()
            started.append(worker)
        for worker in started:
            worker.join()
    except BaseException:
        for worker in started:
            if worker.is_alive():
                worker.terminate()
        for worker in started:
            worker.join()
        raise
    failed = [str(index) for index, worker in enumerate(workers) if worker.exitcode]
    if failed:
        raise BookError(f"GPU workers {', '.join(failed)} exited early. Completed checks can be reused.")
