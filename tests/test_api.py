import json
import secrets
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase

from aiohttp.test_utils import TestClient, TestServer
from api import create_app


class Tokenizer:
    def encode(self, text, **kwargs):
        return SimpleNamespace(ids=list(text))

    def decode(self, ids):
        return "".join(ids)


class ChatTest(IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        key = secrets.token_hex(24)
        self.headers = {"Authorization": f"Bearer {key}"}
        self.body = {
            "model": "kashka",
            "messages": [{"role": "user", "content": "Привет"}],
        }
        self.calls = []

        def answer(tok, job, history, message, avoid):
            job.prompt_tokens = 8
            self.calls.append((job, history, message, avoid))
            return "мяу!"

        app = create_app(key, answer, (Tokenizer(), None))
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)

    async def post(self, **updates):
        return await self.client.post(
            "/v1/chat/completions", headers=self.headers, json=self.body | updates
        )

    async def test_models_and_authentication(self):
        self.assertEqual((await self.client.get("/health")).status, 200)
        self.assertEqual((await self.client.get("/v1/models")).status, 401)
        res = await self.client.get("/v1/models", headers=self.headers)
        self.assertEqual((await res.json())["data"][0]["id"], "kashka")
        res = await self.client.post("/v1/chat/completions", json=self.body)
        self.assertEqual(res.status, 401)
        self.assertEqual(self.calls, [])

    async def test_conversation(self):
        res = await self.post(
            messages=[
                {"role": "system", "content": "Ты кошка."},
                {"role": "user", "content": "Привет"},
                {"role": "assistant", "content": "ку"},
                {"role": "user", "content": [{"type": "text", "text": "как ты?"}]},
            ],
            temperature=0,
            max_completion_tokens=2,
        )
        body = await res.json()
        self.assertEqual(res.status, 200)
        self.assertEqual(body["object"], "chat.completion")
        self.assertEqual(
            body["choices"][0]["message"], {"role": "assistant", "content": "мя"}
        )
        self.assertEqual(body["choices"][0]["finish_reason"], "length")
        self.assertEqual(
            body["usage"],
            {"prompt_tokens": 8, "completion_tokens": 2, "total_tokens": 10},
        )
        job, history, message, avoid = self.calls[-1]
        self.assertEqual(job.system, "Ты кошка.")
        self.assertEqual(job.temperature, 0)
        self.assertEqual(history, [("Привет", "ку")])
        self.assertEqual(message, "как ты?")
        self.assertEqual(avoid, ["ку"])
        await self.post()
        self.assertFalse(self.calls[-1][1])

    async def test_stream(self):
        res = await self.post(
            stream=True, stream_options={"include_usage": True}, stop="!"
        )
        self.assertEqual(res.content_type, "text/event-stream")
        events = (await res.text()).strip().split("\n\n")
        self.assertEqual(events.pop(), "data: [DONE]")
        chunks = [json.loads(event.removeprefix("data: ")) for event in events]
        self.assertEqual(len({e["id"] for e in chunks}), 1)
        self.assertEqual(chunks[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual(chunks[1]["choices"][0]["delta"]["content"], "мяу")
        self.assertEqual(chunks[2]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(chunks[3]["choices"], [])
        self.assertEqual(chunks[3]["usage"]["total_tokens"], 11)

    async def test_validation(self):
        for invalid in [
            {"messages": []},
            {"max_tokens": 0},
            {"stream": "false"},
            {"top_p": 1.5},
            {"temperature": -1},
            {"n": 2},
            {"tools": [{}]},
            {"messages": [{"role": "user", "content": [{"type": "image_url"}]}]},
        ]:
            res = await self.post(**invalid)
            self.assertEqual(res.status, 400)
            self.assertIn("error", await res.json())
        self.assertEqual((await self.post(model="unknown")).status, 404)
        self.assertEqual(self.calls, [])
