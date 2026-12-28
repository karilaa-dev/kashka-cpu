"""Kashka's generation interface backed by ONNX Runtime on CPU."""

import json
import re
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from graph import ensure_graph
from tokenizers import Tokenizer

RNG = np.random.default_rng()


def canonical(text):
    words = re.findall(r"\w+", text.casefold().replace("ё", "е"))
    return " ".join(words)


def prompt(history, message):
    turns = [f"Человек: {q}\nКашка: {a}" for q, a in history[-4:]]
    turns.append(f"Человек: {message}\nКашка:")
    return "\n".join(turns)


class Decoder:
    def __init__(self, model_dir, threads):
        config = json.loads((model_dir / "config.json").read_bytes())
        self.eos = config["eos_token_id"]
        self.layers = config["n_layer"]
        heads = config["n_head"]
        self.empty = np.empty(
            (2, 1, heads, 0, config["n_embd"] // heads), dtype=np.float32
        )

        graph = ensure_graph(model_dir)
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.session = ort.InferenceSession(
            str(graph), options, providers=["CPUExecutionProvider"]
        )

    def steps(self, ids):
        """Feed the prompt once, then reuse per-layer key/value tensors."""
        cache = [self.empty] * self.layers
        offset = 0
        while True:
            feed = {f"past.{i}": state for i, state in enumerate(cache)}
            feed["ids"] = np.asarray([ids], dtype=np.int64)
            feed["positions"] = np.arange(offset, offset + len(ids), dtype=np.int64)[
                None
            ]
            offset += len(ids)
            scores, *cache = self.session.run(None, feed)
            token = yield scores[0, 0]
            ids = [token]


@dataclass
class Completion:
    """Sampling and accounting for one request, sharing the read-only decoder."""

    decoder: Decoder
    limit: int = 40
    temperature: float = 0.85
    top_p: float = 0.92
    system: str = ""
    prompt_tokens: int = 0
    hit_limit: bool = False


def distribution(scores, context, banned, temperature=0.85, top_p=0.92):
    """Return candidate IDs and probabilities in upstream processor order."""
    # Repetition penalty includes the prompt and all generated tokens.
    previous = scores[context]
    scores[context] = np.where(previous < 0, previous * 1.12, previous / 1.12)
    for seq in banned:
        if len(seq) == 1 or context[-(len(seq) - 1) :] == seq[:-1]:
            scores[seq[-1]] = -np.inf
    if temperature < 1e-6:
        return np.array([scores.argmax()]), np.array([1.0])
    scores /= temperature
    # Transformers' default top-k is 50, including ties at the boundary.
    threshold = np.partition(scores, -50)[-50]
    candidates = np.flatnonzero(scores >= threshold)
    ids = candidates[np.argsort(scores[candidates])]
    probs = np.exp(scores[ids] - scores[ids[-1]])
    probs /= probs.sum()
    start = min(
        np.searchsorted(np.cumsum(probs), 1 - top_p, side="right"), len(ids) - 1
    )
    probs = probs[start:].astype(np.float64)
    return ids[start:], probs / probs.sum()


def generate(tok, model, history, message, limit=40, benchmark=False, blocked=()):
    def encode(text):
        return tok.encode(text, add_special_tokens=False).ids

    job = model if isinstance(model, Completion) else Completion(model, limit)
    model = job.decoder
    limit = job.limit
    prefix = job.system + "\n" if job.system else ""
    context = encode(prefix + prompt(history, message))[-192:]
    job.prompt_tokens = len(context)
    stop = {model.eos, encode("\n")[0]}
    banned = [encode(" " + word) for word in blocked if word]
    steps = model.steps(context)
    scores = next(steps)
    output = []
    for i in range(limit):
        if benchmark:
            scores[model.eos] = -np.inf
            token = int(scores.argmax())
        else:
            candidates, probs = distribution(
                scores, context, banned, job.temperature, job.top_p
            )
            token = int(RNG.choice(candidates, p=probs))
            if token in stop:
                break
        output.append(token)
        context.append(token)
        if i + 1 < limit:
            scores = steps.send(token)
    job.hit_limit = len(output) == limit
    return output


def reply(tok, model, history, message, limit=40, benchmark=False, blocked=()):
    ids = generate(tok, model, history, message, limit, benchmark, blocked)
    text = tok.decode(ids, skip_special_tokens=True)
    for mark in (".", "?", "!", ","):
        text = text.replace(" " + mark, mark)
    for suffix in ("n't", "'m", "'s", "'ve", "'re"):
        text = text.replace(" " + suffix, suffix)
    text = text.replace(" ' ", "'")
    return text.partition("\n")[0].strip()


def load(model_dir, threads):
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    return tokenizer, Decoder(model_dir, threads)
