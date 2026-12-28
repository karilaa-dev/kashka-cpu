"""A stateless, text-only OpenAI Chat Completions endpoint for Kashka."""

import asyncio
import hmac
import json
import time
import uuid

from aiohttp import web
from engine import Completion

MODEL = {
    "id": "kashka",
    "object": "model",
    "owned_by": "cryzzone",
    "created": 1798390080,
}


class InvalidRequest(ValueError):
    """Validation messages safe to send to the API client."""


def error(message, status=400, code="invalid_request_error", param=None):
    return web.json_response(
        {"error": {"message": message, "type": code, "param": param, "code": code}},
        status=status,
    )


def text_content(message):
    value = message.get("content")
    if isinstance(value, list) and all(
        isinstance(part, dict)
        and part.get("type") == "text"
        and isinstance(part.get("text"), str)
        for part in value
    ):
        value = "".join(part["text"] for part in value)
    if not isinstance(value, str) or not value.strip():
        raise InvalidRequest("Each message must contain nonempty text.")
    return value.strip()


def conversation(messages):
    if not isinstance(messages, list) or not messages:
        raise InvalidRequest("Provide a nonempty messages array.")
    system, history, pending = [], [], []
    for msg in messages:
        if not isinstance(msg, dict):
            raise InvalidRequest("Expected a message object.")
        text = text_content(msg)
        role = msg.get("role")
        if role in ("system", "developer") and not history and not pending:
            system.append(text)
        elif role == "user":
            pending.append(text)
        elif role == "assistant" and pending:
            history.append(("\n".join(pending), text))
            pending.clear()
        else:
            raise InvalidRequest(
                "Use leading system messages followed by user and assistant turns."
            )
    if not pending:
        raise InvalidRequest("The last message must be from the user.")
    return "\n".join(system), history[-8:], "\n".join(pending)


def options(data, decoder):
    system, history, message = conversation(data.get("messages"))
    if "max_tokens" in data and "max_completion_tokens" in data:
        raise InvalidRequest("Specify only one token limit.")
    limit = data.get("max_completion_tokens", data.get("max_tokens", 40))
    if type(limit) is not int or limit < 1:
        raise InvalidRequest("The token limit must be a positive integer.")
    temperature, top_p = data.get("temperature", 0.85), data.get("top_p", 0.92)
    if type(temperature) not in (float, int) or not 0 <= temperature <= 2:
        raise InvalidRequest("temperature must be between 0 and 2.")
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise InvalidRequest("top_p must be greater than 0 and at most 1.")
    if data.get("n", 1) != 1 or data.get("tools") or data.get("functions"):
        raise InvalidRequest(
            "Only one text completion is supported. Tools are unavailable."
        )
    if data.get("response_format") not in (None, {"type": "text"}):
        raise InvalidRequest("Only text responses are supported.")
    if not isinstance(data.get("stream", False), bool):
        raise InvalidRequest("stream must be a boolean.")
    stream_options = data.get("stream_options", {})
    if not isinstance(stream_options, dict) or not isinstance(
        stream_options.get("include_usage", False), bool
    ):
        raise InvalidRequest("Provide stream_options with a boolean include_usage.")
    stops = data.get("stop") or []
    if isinstance(stops, str):
        stops = [stops]
    if (
        not isinstance(stops, list)
        or len(stops) > 4
        or any(not isinstance(s, str) or not s for s in stops)
    ):
        raise InvalidRequest("stop must be a string or a list of up to four strings.")
    job = Completion(decoder, min(limit, 40), temperature, top_p, system)
    return job, history, message, stops


def complete(answer, tok, job, history, message, stops):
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


async def stream_response(request, meta, text, reason, usage, include_usage):
    response = web.StreamResponse(
        headers={
            "Content-Type": "text/event-stream",
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        }
    )
    await response.prepare(request)
    base = dict(meta, object="chat.completion.chunk")
    # The original filters can reject and regenerate an entire reply.
    # Never stream a draft that might subsequently be discarded.
    for delta, finish in [
        ({"role": "assistant", "content": ""}, None),
        ({"content": text}, None),
        ({}, reason),
    ]:
        event = dict(
            base, choices=[{"index": 0, "delta": delta, "finish_reason": finish}]
        )
        if include_usage:
            event["usage"] = None
        await response.write(
            f"data: {json.dumps(event, ensure_ascii=False)}\n\n".encode()
        )
    if include_usage:
        event = dict(base, choices=[], usage=usage)
        await response.write(f"data: {json.dumps(event)}\n\n".encode())
    await response.write(b"data: [DONE]\n\n")
    await response.write_eof()
    return response


def create_app(key, answer, pair, lock=None):
    if not key:
        raise InvalidRequest("KASHKA_API_KEY is required.")
    lock = lock or asyncio.Lock()
    waiting = 0

    @web.middleware
    async def authorize(request, handler):
        if request.path != "/health":
            auth = request.headers.get("Authorization", "")
            if not hmac.compare_digest(auth.encode(), f"Bearer {key}".encode()):
                return error("Invalid API key.", 401, "invalid_api_key")
        return await handler(request)

    async def health(request):
        return web.json_response({"status": "ok"})

    async def models(request):
        return web.json_response({"object": "list", "data": [MODEL]})

    async def model(request):
        if request.match_info["name"] != MODEL["id"]:
            return error("Unknown model.", 404, "model_not_found", "model")
        return web.json_response(MODEL)

    async def chat(request):
        nonlocal waiting
        try:
            data = await request.json()
            if not isinstance(data, dict):
                raise InvalidRequest("Expected a JSON object.")
            if data.get("model") != MODEL["id"]:
                return error("Use model 'kashka'.", 404, "model_not_found", "model")
            args = options(data, pair[1])
        except InvalidRequest as exc:
            return error(str(exc))
        except web.HTTPRequestEntityTooLarge:
            return error("Request body exceeds 64 KiB.", 413)
        except (
            ValueError,
            RecursionError,
            web.HTTPBadRequest,
            web.HTTPUnsupportedMediaType,
        ):
            return error(
                "Invalid chat request. Supply model 'kashka' and text messages ending with a user turn."
            )
        if waiting >= 4:
            return error("Inference queue is full.", 429, "rate_limit_error")
        waiting += 1
        try:
            async with lock:
                text, reason, usage = await asyncio.to_thread(
                    complete, answer, pair[0], *args
                )
        except Exception as exc:  # noqa: BLE001 - keep internal data out of API errors
            print(f"Inference error ({type(exc).__name__})")
            return error("Inference failed.", 500, "server_error")
        finally:
            waiting -= 1
        meta = {
            "id": "chatcmpl-" + uuid.uuid4().hex,
            "created": int(time.time()),
            "model": MODEL["id"],
        }
        if data.get("stream"):
            include = (data.get("stream_options") or {}).get("include_usage", False)
            return await stream_response(request, meta, text, reason, usage, include)
        return web.json_response(
            {
                **meta,
                "object": "chat.completion",
                "usage": usage,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": reason,
                    }
                ],
            }
        )

    app = web.Application(middlewares=[authorize], client_max_size=64 * 1024)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", models)
    app.router.add_get("/v1/models/{name}", model)
    app.router.add_post("/v1/chat/completions", chat)
    return app


async def serve(key, bot, pair, discord):
    client = bot.Kashka(discord[1], pair) if discord else None
    app = create_app(key, bot.answer, pair, client.lock if client else None)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "0.0.0.0", 8000).start()
        print("Kashka Chat Completions listening on port 8000")
        if client is None:
            await asyncio.Event().wait()
        else:
            async with client:
                await client.start(discord[0])
    finally:
        await runner.cleanup()
