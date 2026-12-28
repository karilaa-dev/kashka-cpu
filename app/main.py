"""CLI for preparing, testing and running the CPU Discord client."""

import argparse
import asyncio
import os
import re
import resource
import statistics
import tempfile
import time
import unittest
from pathlib import Path

import upstream
from tune import thread_limit, tune


def settings():
    token = os.environ.get("DISCORD_TOKEN", "").strip()
    channels = [
        item.strip() for item in os.environ.get("KASHKA_CHANNELS", "").split(",")
    ]
    if not token or re.search(r"""[\s'"]""", token):
        raise SystemExit("Set DISCORD_TOKEN to the bot token.")
    if not all(re.fullmatch("[1-9][0-9]{15,19}", item) for item in channels):
        raise SystemExit("Set KASHKA_CHANNELS to comma-separated Discord channel IDs.")
    return token, {int(item) for item in channels}


def benchmark(pair):
    from engine import generate

    for prompt in ("привет, как дела?", "Привет! " * 80):
        times = []
        for _ in range(6):
            start = time.perf_counter()
            result = generate(*pair, [], prompt, benchmark=True)
            times.append(time.perf_counter() - start)
            if len(result) != 40:
                raise RuntimeError("Expected exactly 40 generated tokens")
        median = statistics.median(times[1:])
        print(f"40 tokens in {median:.3f}s median ({40 / median:.1f} tokens/s)")
    print(
        f"Process peak RSS: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB"
    )


def main():
    parser = argparse.ArgumentParser(description="Kashka CPU · FP32")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--prepare", action="store_true", help="verify and cache upstream files"
    )
    group.add_argument(
        "--test", action="store_true", help="test the model without Discord"
    )
    group.add_argument("--prompt", help="generate one answer without Discord")
    group.add_argument(
        "--benchmark", action="store_true", help="time fixed-length generation"
    )
    group.add_argument(
        "--tune", action="store_true", help="benchmark thread counts and CPU placement"
    )
    args = parser.parse_args()
    if not (
        args.tune
        or args.prepare
        or args.test
        or args.benchmark
        or args.prompt is not None
    ):
        api_key = os.environ.get("KASHKA_API_KEY", "").strip()
        discord = settings() if os.environ.get("DISCORD_TOKEN") or not api_key else None
    threads = os.environ.get("KASHKA_THREADS", "4")
    if not threads.isdigit() or not 1 <= int(threads) <= 256:
        parser.error("KASHKA_THREADS must be an integer from 1 to 256")
    threads = thread_limit(int(threads))
    cache = upstream.prepare(Path(os.environ.get("KASHKA_DATA", "/data")))
    print(f"Verified cryzzone/Kashka at {upstream.REVISION[:12]}")
    if args.prepare:
        from graph import ensure_graph

        ensure_graph(cache / "model")
        return

    if args.tune:
        tune(cache / "model", threads)
        return

    from engine import generate, load

    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        bot = upstream.load_client(cache, work)
        pair = load(cache / "model", threads)
        print(f"ONNX Runtime · CPU · FP32 · {threads} threads")
        if args.benchmark:
            benchmark(pair)
        elif args.test:
            suite = unittest.defaultTestLoader.loadTestsFromName("test_variety")
            if not unittest.TextTestRunner().run(suite).wasSuccessful():
                raise SystemExit(1)
            # A greedy check cannot pass via the dialogue module's text fallback.
            ids = generate(*pair, [], "как тебя зовут?", limit=2, benchmark=True)
            if ids != [531, 2356]:
                raise SystemExit(
                    f"Unexpected token IDs for the reference prompt: {ids}"
                )
            print("Кашка —", bot.answer(*pair, [], "привет, как дела?"))
        elif args.prompt is not None:
            print(bot.answer(*pair, [], args.prompt[:400]))
        elif api_key:
            from api import serve

            asyncio.run(serve(api_key, bot, pair, discord))
        else:
            token, channels = discord
            print("Connecting to Discord…")
            bot.Kashka(channels, pair).run(token)


if __name__ == "__main__":
    main()
