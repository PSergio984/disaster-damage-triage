"""Rebuild fixed_model.onnx, a stand-in model that gives every photo the same answer.

uv run --no-project --with onnx==1.24.0 tests/fixtures/make_fixed_model.py
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper

PROBABILITIES = [0.01, 0.95, 0.5, 0.25, 0.1, 0.9, 0.75, 0.99, 0.4, 0.97, 0.2, 0.98]

fixed = helper.make_tensor("fixed", TensorProto.FLOAT, [1, 12], PROBABILITIES)
graph = helper.make_graph(
    [helper.make_node("Constant", [], ["probabilities"], value=fixed)],
    "fixed",
    [helper.make_tensor_value_info("photo", TensorProto.UINT8, [1, 4, 6, 3])],
    [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [1, 12])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=10)
helper.set_model_props(model, {"model_version": "fixed-1"})
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name("fixed_model.onnx"))
