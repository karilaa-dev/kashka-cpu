"""Keep native model allocations in one disposable, serial worker process."""

import asyncio
import multiprocessing
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path

IDLE_SECONDS = 180


@cache
def load_model(folder, threads):
    # Only the spawned worker imports ONNX Runtime and the dialogue modules.
    start = time.monotonic()
    import upstream
    from engine import load

    work = tempfile.TemporaryDirectory()
    answer = upstream.load_answer(folder, Path(work.name))
    pair = load(folder / "model", threads)
    print(f"Loaded FP32 model in {time.monotonic() - start:.3f}s ({threads} threads)")
    return work, answer, *pair


def infer(folder, threads, settings, history, message, stops):
    _, answer, tok, decoder = load_model(folder, threads)
    from engine import Completion

    job = Completion(decoder, **settings)
    text = answer(tok, job, history, message, avoid=[a for _, a in history])
    reason = "length" if job.hit_limit else "stop"
    for stop in stops:
        if stop in text:
            text = text.partition(stop)[0]
            reason = "stop"
    # Filters can inflect words or substitute a fallback. Enforce the limit
    # again on the actual response while preserving valid UTF-8.
    tokens = tok.encode(text, add_special_tokens=False).ids
    if len(tokens) > job.limit:
        text = tok.decode(tokens[: job.limit]).rstrip("\ufffd")
        tokens = tok.encode(text, add_special_tokens=False).ids
        reason = "length"
    usage = {
        "prompt_tokens": job.prompt_tokens,
        "completion_tokens": len(tokens),
        "total_tokens": job.prompt_tokens + len(tokens),
    }
    return text, reason, usage


class Runtime:
    """A single consumer owns the worker, including timeouts and shutdown."""

    def __init__(self, folder, threads, idle_seconds=IDLE_SECONDS):
        self.folder = folder
        self.threads = threads
        self.idle_seconds = idle_seconds
        self.queue = asyncio.Queue()

    async def submit(self, args):
        result = asyncio.get_running_loop().create_future()
        self.queue.put_nowait((args, result))
        return await result

    async def lifecycle(self, app):
        task = asyncio.create_task(self._serve())
        try:
            yield
        finally:
            self.queue.put_nowait(None)
            await task

    async def _serve(self):
        loop = asyncio.get_running_loop()
        pool = None
        while True:
            # Only time out while waiting for work, never during generation.
            try:
                if pool is None:
                    item = await self.queue.get()
                else:
                    item = await asyncio.wait_for(self.queue.get(), self.idle_seconds)
            except TimeoutError:
                await asyncio.to_thread(pool.shutdown)
                print("Unloaded idle model")
                pool = None
                continue

            if item is None:
                if pool is not None:
                    await asyncio.to_thread(pool.shutdown)
                return

            args, result = item
            try:
                if result.cancelled():
                    continue
                if pool is None:
                    pool = ProcessPoolExecutor(
                        max_workers=1, mp_context=multiprocessing.get_context("spawn")
                    )
                reply = await loop.run_in_executor(
                    pool, infer, self.folder, self.threads, *args
                )
                if not result.cancelled():
                    result.set_result(reply)
                del reply
            except Exception as exc:  # noqa: BLE001 - relay worker failures to the request
                # Recover from a failed load or worker crash on the next chat.
                if not result.cancelled():
                    result.set_exception(exc)
                if pool is not None:
                    await asyncio.to_thread(pool.shutdown)
                    pool = None
            finally:
                del item, args, result
