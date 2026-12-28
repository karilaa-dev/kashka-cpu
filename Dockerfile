# Optional unmodified client. Its own setup downloads the model on first use.
FROM python:3.11-slim-bookworm AS original
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /original
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 \
    && python -m pip install --no-cache-dir transformers==4.55.4 discord.py==2.7.1 pymorphy3==2.0.6 numpy==2.2.6 \
    && chown 10001:10001 /original
COPY app/upstream.py app/upstream.sha256 /tools/
USER 10001:10001
RUN PYTHONPATH=/tools python -c "from pathlib import Path; from upstream import prepare; prepare(Path.cwd(), original=True)"
ENTRYPOINT ["python", "bot.py"]

FROM python:3.11-slim-bookworm AS base
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    ORT_DISABLE_TELEMETRY=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false KASHKA_DATA=/data
WORKDIR /app
COPY requirements.txt .
RUN python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r requirements.txt \
    && python -m pip check \
    && python -c "import onnxruntime, onnx, discord, pymorphy3, tokenizers" \
    && mkdir -p /data && chown 10001:10001 /data
COPY app/ /app/
USER 10001:10001
EXPOSE 8000
ENTRYPOINT ["python", "/app/main.py"]

# For personal use when a self-contained, offline image is needed.
FROM base AS bundled
RUN python /app/main.py --prepare

# The public build fetches upstream files directly on first launch.
FROM base AS runtime
