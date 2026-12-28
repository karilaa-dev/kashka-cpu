#!/usr/bin/env bash
# Test both engines with the same weights, isolated from Discord and the network.
set -euo pipefail
image="${1:-kashka-cpu:local}"
cache="${2:-kashka-quality}"
docker build --target original -t kashka-cpu:original .
docker run --rm -v "$cache:/data" "$image" --prepare
shared=(--rm --network none -v "$cache:/data:ro" -v "$PWD/tests:/tests:ro")
docker run "${shared[@]}" --memory 3g --cpus 2 "$image" --test

docker run "${shared[@]}" -e PYTHONPATH=/original --entrypoint sh kashka-cpu:original -ec '
    ln -s /data/*/model/model.safetensors model/
    python /tests/parity.py reference /tmp/reference.json
    cat /tmp/reference.json
' | docker run -i "${shared[@]}" -e PYTHONPATH=/app --entrypoint sh "$image" -ec '
    python /tests/parity.py compare - /data/*/model
'
