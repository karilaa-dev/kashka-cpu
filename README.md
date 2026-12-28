# Kashka CPU

[![Docker](https://github.com/karilaa-dev/kashka-cpu/actions/workflows/docker.yml/badge.svg)](https://github.com/karilaa-dev/kashka-cpu/actions/workflows/docker.yml)

An OpenAI-compatible Chat Completions server for [cryzzone/Kashka](https://github.com/cryzzone/Kashka). Run it on a Linux CPU with Docker. ONNX Runtime reads the original FP32 weights directly and uses Kashka's dialogue filters and Russian morphology. No GPU, quantization or paid inference service is required.

[OpenAPI 3.0 schema](openapi.yaml) · [Raw YAML for client generators](https://raw.githubusercontent.com/karilaa-dev/kashka-cpu/main/openapi.yaml) · [GitHub Releases](https://github.com/karilaa-dev/kashka-cpu/releases/latest)

## Start the API

Set `KASHKA_API_KEY` to a private random value in your environment. Use the same value in the calling application. For a local trial you can generate a key in your current shell with `export KASHKA_API_KEY="$(openssl rand -hex 32)"`.

```sh
docker run -d --name kashka -p 127.0.0.1:8000:8000 \
  -e KASHKA_API_KEY -e KASHKA_THREADS=2 -v kashka-data:/data \
  ghcr.io/karilaa-dev/kashka-cpu:v2.1.0
docker logs -f kashka
```

The first run downloads about 1.43 GB of checksum-verified upstream files from GitHub to a named volume. Later starts can use the cache offline. Allow 4 GB of free disk space for the model, runtime and build cache. A 4 GB Linux host is a reasonable starting point for one server.

### Loading on demand

The API verifies the files on disk at startup. The first valid, authenticated chat request starts one inference worker and waits for the original FP32 model to load. Allow a few extra seconds for this first reply. Overlapping requests share the worker and run in order.

After **three minutes** without work following the last completion, the worker exits and releases its memory. The API keeps listening. The next chat loads the cached files without downloading them again. Health checks, model discovery and rejected requests do not start the worker or extend its lifetime. The operating system may keep file data in reclaimable cache.

### Docker Compose

```sh
git clone https://github.com/karilaa-dev/kashka-cpu.git
cd kashka-cpu
docker compose up -d --build
docker compose logs -f kashka
```

Compose reads the exported key. You can also copy `.env.example` to `.env` and configure the key and thread count there. Keep this file private. Compose sets a 3 GiB memory limit and leaves CPU time unrestricted. Use `docker compose down` to stop the service while keeping the cache.

## OpenAI-compatible Chat Completions

| Client setting | Value |
| --- | --- |
| OpenAI base URL | `http://127.0.0.1:8000/v1` on the host or `http://kashka:8000/v1` on the Compose network |
| Model | `kashka` |
| Authentication | `Authorization: Bearer <KASHKA_API_KEY>` |
| Chat | `POST /v1/chat/completions` |
| Model discovery | `GET /v1/models` and `GET /v1/models/kashka` |
| Readiness | `GET /health` returns `{"status":"ok"}` when the API is ready, including while idle. No authentication required. |

Compose publishes the API on loopback by default. `KASHKA_API_BIND` and `KASHKA_API_PORT` control the host binding. For remote clients use a private network or an HTTPS reverse proxy. Keep the API key out of browser code.

### Python client

Use the OpenAI Python SDK in your application. The key is for your local service.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key=os.environ["KASHKA_API_KEY"])
reply = client.chat.completions.create(
    model="kashka",
    messages=[{"role": "user", "content": "как тебя зовут?"}],
    temperature=0,
    max_tokens=40,
)
print(reply.choices[0].message.content)
```

### HTTP example

```sh
curl -sS http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $KASHKA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"kashka","messages":[{"role":"user","content":"как тебя зовут?"}],"temperature":0}'
```

```json
{
  "id": "chatcmpl-example",
  "object": "chat.completion",
  "created": 1798484396,
  "model": "kashka",
  "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "кашка"}, "finish_reason": "stop"}
  ],
  "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}
}
```

- Requests are stateless. Include prior `user` and `assistant` turns in `messages` and end with a `user` message. Text strings and text parts are supported. Leading `system` and `developer` text is prepended as context. Kashka is a small dialogue model with a 192-token input window and may ignore instructions.
- Use `max_tokens` or `max_completion_tokens`. Replies are limited to 40 tokens. Defaults are `temperature=0.85`, `top_p=0.92` and `stream=false`. Temperature zero selects the highest-scoring allowed token. Up to four stop strings are accepted. Usage counts the final prompt and delivered reply, excluding discarded attempts.
- With `stream=true`, read SSE `data:` records as `chat.completion.chunk` objects. There is a role delta, one validated `choices[0].delta.content` delta and a finish chunk (`stop` or `length`). Kashka filters whole replies before delivery. With `stream_options.include_usage=true`, a final usage event has an empty `choices` array. The stream ends with `data: [DONE]`.
- This is a text-only Chat Completions subset. Replies can contain profanity or false information. One answer per request. No tools, images, embeddings, structured output or Responses API. Requests are limited to 64 KiB. Errors use `error.message` and `error.code` with HTTP 400, 401, 404, 413 or 429 for invalid input, failed authentication, unknown models, oversized bodies or a full queue.

## AMD EPYC and other multi-core hosts

Use `KASHKA_THREADS` in `.env` to choose how many threads ONNX Runtime uses for inference. Compose sets no CPU quota. By default the engine uses up to four threads, respecting any CPU limits the host already applies. To leave more room for other work, try two threads.

```dotenv
KASHKA_THREADS=2
```

On an [EPYC 9645](https://www.amd.com/en/products/processors/server/epyc/9005-series/amd-epyc-9645.html), benchmark within the resources assigned to your server. A VPS may expose only a few of the host's cores. The [ONNX Runtime CPU kernels](https://github.com/microsoft/onnxruntime/blob/v1.32.0/onnxruntime/core/mlas/lib/platform.cpp) select AVX-512 for supported operations when the CPU and operating system expose it. The model stays in FP32.

For a four-vCPU allocation, this command tests up to four inference threads without changing the Docker CPU quota.

```sh
KASHKA_THREADS=4 docker compose run --rm kashka --tune
```

The command needs no API key. The default sweep tests 1, 2 and 4 threads. Both the benchmark and the API server respect the visible CPU affinity and container quota. For each count it times short and long prompts, with 8 generated tokens each. On Linux systems that expose topology, it also tests one hardware thread per physical core on a [single NUMA node](https://onnxruntime.ai/docs/performance/tune-performance/threading.html). Each trial runs in a fresh process. Only one model is resident at a time.

Use the suggested `KASHKA_THREADS` in `.env` if it improves latency. Leave `KASHKA_CPUSET` empty for normal scheduling. Setting it explicitly pins the process to the listed CPU IDs. The suggestion prefers fewer threads and normal scheduling when within 5% of the fastest combined median. Rerun after a VM resize or migration because CPU IDs can change. No host configuration is modified.

## Inference and quality

The graph maps the 24 GPT-2 blocks to CPU attention with a key/value cache and projects only the final position to vocabulary logits. The tokenizer, 192-token input window, 40-token reply limit, repetition penalty (1.12), temperature (0.85), top-k (50), top-p (0.92), stop tokens and blocked sequences follow upstream. The repetition penalty includes the prompt.

With ONNX Runtime 1.32.0 on an Intel i5-1240P with two threads, the Docker process peaked at 1,666 MiB RSS. Median time to generate 40 greedy tokens was 1.63 s after an 11-token prompt and 2.07 s after a 167-token prompt. The upstream PyTorch runs on the same machine took 1.97 s and 2.68 s. These are single-machine measurements with one warm-up and five timed runs. Actual chat replies vary in length and may trigger retries.

```sh
KASHKA_THREADS=2 docker compose run --rm kashka --benchmark
docker build -t kashka-cpu:local .
tests/quality.sh
```

The quality test compares next-token probabilities after sampling filters against the original PyTorch engine. It feeds both engines the same prefixes, including multilingual text, long inputs, prior turns and blocked replies. The local run with ONNX Runtime 1.32.0 matched the highest-probability token at all 101 positions across 14 prompts. Maximum total variation distance was 0.000014. This checks numerical agreement on a sample. Random replies can differ.

## Offline inference

**Self-contained ONNX image** for local use. Building needs internet access. The resulting image can run inference without network access or a volume.

```sh
docker build --target bundled -t kashka-cpu:bundled .
docker run --rm --network none kashka-cpu:bundled --test
```

## Download the image without a registry

The [latest release](https://github.com/karilaa-dev/kashka-cpu/releases/latest) includes a Linux amd64 Docker archive and checksum. These commands work without a registry account.

```sh
base=https://github.com/karilaa-dev/kashka-cpu/releases/latest/download
curl -fLO "$base/kashka-cpu-linux-amd64.tar.gz"
curl -fLO "$base/SHA256SUMS"
sha256sum -c SHA256SUMS && docker load -i kashka-cpu-linux-amd64.tar.gz
docker run --rm -v kashka-data:/data ghcr.io/karilaa-dev/kashka-cpu:latest --test
```

To use the loaded image with Compose, add `KASHKA_IMAGE=ghcr.io/karilaa-dev/kashka-cpu:latest` to your local `.env` and use `docker compose up -d --no-build --pull never`. Plain Docker and Compose each create their own volume by default.

## Builds and provenance

GitHub Actions builds the default image and runs offline tests on pushes to main and pull requests. A manual workflow run or version tag also checks the worker lifecycle with real weights and compares the model against PyTorch. A `vX.Y.Z` tag publishes the tested Docker archive and SHA-256 checksum to a public GitHub Release. The workflow then attempts to mirror the same image to GHCR. Registry access depends on package permissions.

This independent packaging project pins [Kashka at a8dccb0](https://github.com/cryzzone/Kashka/tree/a8dccb0ffb5638802d15e43313d5318ce6b9e680). The [manifest](app/upstream.sha256) covers all fetched files. The public image and this repository omit the upstream source and weights. GitHub must serve them for first use. Upstream has no license file at the pinned revision. Check permissions before redistributing a bundled image.

The runtime uses Python 3.11. To refresh the dependency lock, run `uv pip compile --python 3.11 requirements.in --generate-hashes --no-header -o requirements.txt`.
