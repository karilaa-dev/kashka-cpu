"""Compare the distribution after all sampling processors on the same prefixes.

Run 'reference' inside the original PyTorch image and 'compare' in the ONNX
image. The temporary reference JSON is only needed between the two runs.
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

CASES = [
    ([], text, [])
    for text in (
        "привет, как дела?",
        "ты любишь рыбу?",
        "как тебя зовут?",
        "ты кто?",
        "Почему небо голубое?",
        "что делаешь?",
        "что на ужин?",
        "Какой твой любимый цвет?",
        "как зовут твоего хозяина?",
        "как настроение?",
        "what are you doing?",
        "Привет! " * 120,
    )
] + [
    ([("как тебя зовут?", "кашка"), ("как дела?", "отлично")], "а ещё?", ["нормально"]),
    ([], "ты любишь рыбу?", ["да", "очень люблю"]),
]


def reference():
    import engine
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(1234)
    tok, model = engine.load()
    records = []
    for history, text, blocked in CASES:

        def encode(value):
            return tok.encode(value, add_special_tokens=False)

        ids = encode(engine.prompt(history, text))[-192:]
        x = torch.tensor([ids])
        result = model.generate(
            x,
            attention_mask=torch.ones_like(x),
            max_new_tokens=40,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=[tok.eos_token_id, encode("\n")[0]],
            bad_words_ids=[encode(" " + word) for word in blocked] or None,
            do_sample=True,
            temperature=0.85,
            top_p=0.92,
            repetition_penalty=1.12,
            output_scores=True,
            return_dict_in_generate=True,
        )
        samples = []
        for token, raw in zip(
            result.sequences[0, len(ids) :], result.scores, strict=True
        ):
            probs = raw[0].softmax(dim=-1)
            index = torch.nonzero(probs).flatten()
            samples.append((int(token), index.tolist(), probs[index].tolist()))
        records.append((ids, samples))
    return records


def compare(folder, work, records):
    import engine

    tok, model = engine.load(folder, work, 2)
    distances, matches = [], []
    for (history, text, blocked), (ids, samples) in zip(CASES, records, strict=True):

        def encode(value):
            return tok.encode(value, add_special_tokens=False).ids

        context = encode(engine.prompt(history, text))[-192:]
        if ids != context:
            raise AssertionError(f"Prompt differs for {text!r}")
        banned = [encode(" " + word) for word in blocked]
        steps = model.steps(context)
        previous = None
        for token, expected_ids, expected_probs in samples:
            logits = steps.send(previous)
            candidates, probs = engine.distribution(logits, context, banned)
            delta = np.zeros_like(logits, dtype=np.float64)
            delta[expected_ids] = expected_probs
            delta[candidates] -= probs
            distances.append(np.abs(delta).sum() / 2)
            matches.append(
                expected_ids[np.argmax(expected_probs)] == candidates[probs.argmax()]
            )
            previous = token
            context.append(token)
    print(
        f"{len(CASES)} prompts, {sum(matches)}/{len(matches)} top tokens match. "
        f"Total variation: mean {np.mean(distances):.6g}, maximum {max(distances):.6g}"
    )
    if not all(matches) or not max(distances) < 0.001:
        raise AssertionError("Sampling parity regression")


if __name__ == "__main__":
    mode, path = sys.argv[1:3]
    if mode == "reference":
        Path(path).write_text(json.dumps(reference()))
    elif mode == "compare":
        with tempfile.TemporaryDirectory() as work:
            records = (
                json.load(sys.stdin)
                if path == "-"
                else json.loads(Path(path).read_text())
            )
            compare(Path(sys.argv[3]), Path(work), records)
    else:
        raise SystemExit("Expected reference or compare")
