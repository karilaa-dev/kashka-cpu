#!/usr/bin/env bash
# Test both engines with the same weights, with networking disabled during inference.
set -euo pipefail
image="${1:-kashka-cpu:local}"
cache="${2:-kashka-quality}"
docker build --target reference -t kashka-cpu:reference .
docker run --rm -v "$cache:/data" "$image" --prepare
shared=(--rm --network none -v "$cache:/data:ro" -v "$PWD/tests:/tests:ro")
docker run "${shared[@]}" --memory 3g -e KASHKA_THREADS=2 "$image" --test

docker run "${shared[@]}" --memory 3g -e PYTHONPATH=/app --entrypoint python "$image" /tests/lifecycle.py

docker run "${shared[@]}" -e PYTHONPATH=/reference --entrypoint sh kashka-cpu:reference -ec '
    ln -s /data/*/model/model.safetensors model/
    python /tests/parity.py reference /tmp/reference.json
    cat /tmp/reference.json
' | docker run -i "${shared[@]}" -e PYTHONPATH=/app --entrypoint sh "$image" -ec '
    python /tests/parity.py compare - /data/*/model
'
