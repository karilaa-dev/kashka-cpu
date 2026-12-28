"""Exercise the real ONNX worker in the release image, with a short idle timer."""

import asyncio
import multiprocessing
import secrets
from pathlib import Path

import upstream
from aiohttp.test_utils import TestClient, TestServer
from api import create_app
from inference import Runtime


async def check():
    folder = upstream.prepare(Path("/data"))
    key = secrets.token_hex(32)
    headers = {"Authorization": f"Bearer {key}"}
    runtime = Runtime(folder, threads=2, idle_seconds=1)
    app = create_app(key, runtime)
    async with TestClient(TestServer(app)) as client:

        async def chat():
            response = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={
                    "model": "kashka",
                    "temperature": 0,
                    "messages": [{"role": "user", "content": "как тебя зовут?"}],
                },
            )
            assert response.status == 200
            body = await response.json()
            assert body["choices"][0]["message"]["content"] == "кашка"

        assert (await client.get("/health")).status == 200
        assert (await client.get("/v1/models", headers=headers)).status == 200
        assert not multiprocessing.active_children()
        await asyncio.gather(chat(), chat())
        (worker,) = multiprocessing.active_children()
        for _ in range(100):
            if not worker.is_alive():
                break
            await asyncio.sleep(0.1)
            assert (await client.get("/health")).status == 200
        assert worker.exitcode == 0
        await chat()
        (next_worker,) = multiprocessing.active_children()
        assert next_worker.pid != worker.pid
    assert not multiprocessing.active_children()
    print("Verified lazy load, shared worker, idle exit, reload and cleanup")


if __name__ == "__main__":
    asyncio.run(check())
