"""Generate weight-free SRVGG recipes from verified official v0.2.5.0 files.

Run from the repository root with the checkpoint directory as argument.
Requires torch and onnx for development only. No executable checkpoint data
is loaded by the application.
"""
import hashlib
import struct
import sys
from pathlib import Path

import onnx
import torch
from onnx import helper as h, numpy_helper as nh

MODELS = {
    "animevideov3": (16, "b8a8376811077954d82ca3fcf476f1ac3da3e8a68a4f4d71363008000a18b75d"),
    "general-x4v3": (32, "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"),
}


def export(name, depth, digest):
    path = Path(sys.argv[1]) / f"realesr-{name}.pth"
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != digest:
        raise ValueError("Unexpected checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)["params"]
    nodes, params = [], []

    def param(key, slope=False):
        value = state.pop(key)
        if slope:
            value = value.reshape(64, 1, 1)
        params.append(nh.from_array(value.numpy(), key))
        return key

    x = "input"
    for i in range(depth + 2):
        prefix = f"body.{2*i}."
        y = f"c{i}" if i <= depth else "features"
        nodes.append(h.make_node("Conv", [x, param(prefix+"weight"), param(prefix+"bias")],
                                 [y], kernel_shape=[3, 3], pads=[1, 1, 1, 1], name=y))
        if i <= depth:
            x = f"p{i}"
            nodes.append(h.make_node("PRelu", [y, param(f"body.{2*i+1}.weight", True)], [x], name=x))
    if state:
        raise ValueError("Unexpected tensors")

    def tensor(key, channels):
        return h.make_tensor_value_info(key, 1, [1, channels, "height", "width"])

    graph = h.make_graph(nodes, name, [tensor("input", 3)], [tensor("features", 48)], params)
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    blob = model.SerializeToString()
    recipe = bytearray()
    pos = 0
    for p in params:
        start = blob.index(p.raw_data, pos)
        recipe.extend(struct.pack("<III", start - pos, source.index(p.raw_data), len(p.raw_data)))
        recipe.extend(blob[pos:start])
        pos = start + len(p.raw_data)
    recipe.extend(struct.pack("<III", len(blob) - pos, 0, 0))
    recipe.extend(blob[pos:])
    if len(recipe) > 32768:
        raise ValueError("Unexpected graph recipe size")
    Path(f"src/srvgg/{name}.bin").write_bytes(recipe)
    print(name, len(recipe), len(blob), hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    for model_name, args in MODELS.items():
        export(model_name, *args)
