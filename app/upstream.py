"""Fetch one fixed upstream revision and authenticate every file before use."""

import hashlib
import os
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

REVISION = "a8dccb0ffb5638802d15e43313d5318ce6b9e680"
WEIGHTS = "model/model.safetensors"
ORIGINAL_ONLY = {
    "engine.py",
    "setup_kashka.py",
    "model/generation_config.json",
    "model/merges.txt",
    "model/special_tokens_map.json",
    "model/tokenizer_config.json",
    "model/vocab.json",
}
MANIFEST = Path(__file__).with_name("upstream.sha256")
DIGESTS = {
    name: sha
    for sha, name in (line.split() for line in MANIFEST.read_text().splitlines())
}


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def fetch(name, path):
    base = (
        "media.githubusercontent.com/media"
        if name == WEIGHTS
        else "raw.githubusercontent.com"
    )
    url = f"https://{base}/cryzzone/Kashka/{REVISION}/{name}"
    limit = 1_423_517_184 if name == WEIGHTS else 6_000_000
    print(f"Downloading {name} from cryzzone/Kashka…", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
                partial = Path(temp.name)
                try:
                    sha = hashlib.sha256()
                    with urlopen(url, timeout=90) as response:
                        while chunk := response.read(1024 * 1024):
                            if temp.tell() + len(chunk) > limit:
                                raise ValueError(f"Unexpected size for {name}")
                            sha.update(chunk)
                            temp.write(chunk)
                    if sha.hexdigest() != DIGESTS[name]:
                        raise ValueError(f"SHA-256 mismatch for {name}")
                    temp.flush()
                    os.replace(partial, path)
                    return
                finally:
                    partial.unlink(missing_ok=True)
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def prepare(root: Path, *, original=False):
    cache = root if original else root / REVISION
    for name, expected in DIGESTS.items():
        if original and name == WEIGHTS:
            continue
        if not original and name in ORIGINAL_ONLY:
            continue
        path = cache / name
        if not path.is_file() or digest(path) != expected:
            fetch(name, path)
    return cache


def load_client(cache: Path, work: Path):
    # Never put the writable download cache on sys.path. Copy only pinned
    # Python sources to a private directory, without any cached bytecode.
    for name, expected in DIGESTS.items():
        if not name.endswith(".py") or name in ORIGINAL_ONLY:
            continue
        source = (cache / name).read_bytes()
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {name}")
        if name == "bot.py":
            # Keep the Discord class and its event handlers. Our CLI handles
            # configuration, model preparation and the ONNX session instead.
            source = source.split(b"\ndef main():", 1)[0]
            source = source.replace(
                b"from setup_kashka import settings, ensure_model\n", b""
            )
            source = source.replace(b"import torch\n", b"")
            source = source.replace(b"from engine import load\n", b"")
        (work / name).write_bytes(source)
    sys.path.append(str(work))
    import bot

    return bot
