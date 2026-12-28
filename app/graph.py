"""Build a small GPT-2 graph that points directly into Kashka's FP32 safetensors."""

import json
import tempfile
from pathlib import Path

from onnx import TensorProto as T
from onnx import helper as h


def build(folder: Path):
    config = json.loads((folder / "config.json").read_bytes())
    heads, width = config["n_head"], config["n_embd"]
    weights = folder / "model.safetensors"
    with weights.open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(size))
    tensors = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if entry["dtype"] != "F32":
            raise ValueError("Expected float32 checkpoint")
        begin, end = entry["data_offsets"]
        tensor = T(
            name=name, dims=entry["shape"], data_type=T.FLOAT, data_location=T.EXTERNAL
        )
        for k, v in [
            ("location", weights.name),
            ("offset", 8 + size + begin),
            ("length", end - begin),
        ]:
            tensor.external_data.add(key=k, value=str(v))
        tensors.append(tensor)
    tensors.append(h.make_tensor("last", T.INT64, [1], [-1]))
    inputs = [
        h.make_tensor_value_info(name, T.INT64, [1, "length"])
        for name in ("ids", "positions")
    ]
    outputs = [
        h.make_tensor_value_info("logits", T.FLOAT, [1, 1, config["vocab_size"]])
    ]
    nodes = []

    def op(kind, *args, domain="", **attrs):
        out = "v" + str(len(nodes))
        nodes.append(h.make_node(kind, args, [out], domain=domain, **attrs))
        return out

    def norm(x, name):
        return op(
            "LayerNormalization",
            x,
            name + ".weight",
            name + ".bias",
            epsilon=config["layer_norm_epsilon"],
        )

    def linear(x, name):
        return op("Add", op("MatMul", x, name + ".weight"), name + ".bias")

    embedding = "transformer.wte.weight"
    x = op(
        "Add",
        op("Gather", embedding, "ids"),
        op("Gather", "transformer.wpe.weight", "positions"),
    )
    for i in range(config["n_layer"]):
        base = f"transformer.h.{i}."
        past, present = f"past.{i}", f"present.{i}"
        inputs.append(
            h.make_tensor_value_info(
                past, T.FLOAT, [2, 1, heads, "past", width // heads]
            )
        )
        outputs.append(
            h.make_tensor_value_info(
                present, T.FLOAT, [2, 1, heads, "total", width // heads]
            )
        )
        qkv = base + "attn.c_attn"
        attention = f"attention.{i}"
        nodes.append(
            h.make_node(
                "Attention",
                [norm(x, base + "ln_1"), qkv + ".weight", qkv + ".bias", "", past],
                [attention, present],
                domain="com.microsoft",
                num_heads=heads,
                unidirectional=1,
            )
        )
        x = op("Add", x, linear(attention, base + "attn.c_proj"))
        mlp = linear(norm(x, base + "ln_2"), base + "mlp.c_fc")
        x = op(
            "Add",
            x,
            linear(op("FastGelu", mlp, domain="com.microsoft"), base + "mlp.c_proj"),
        )

    x = norm(op("Gather", x, "last", axis=1), "transformer.ln_f")
    nodes.append(
        h.make_node("MatMul", [x, op("Transpose", embedding, perm=[1, 0])], ["logits"])
    )
    graph = h.make_graph(nodes, "kashka", inputs, outputs, initializer=tensors)
    model = h.make_model(
        graph,
        ir_version=10,
        opset_imports=[h.make_opsetid("", 17), h.make_opsetid("com.microsoft", 1)],
    )
    return model.SerializeToString()


def ensure_graph(folder: Path) -> Path:
    # ONNX Runtime resolves external data relative to this graph. Only use the
    # exact graph our pinned code generates, even when a volume is reused.
    expected = build(folder)
    path = folder / "kashka-fp32.onnx"
    if not path.is_file() or path.is_symlink() or path.read_bytes() != expected:
        with tempfile.NamedTemporaryFile(dir=folder, delete=False) as out:
            out.write(expected)
        Path(out.name).replace(path)
    return path
