"""A tiny split Canary artifact directory whose graphs keep the real ONNX contracts.

``write_tiny_canary_split`` writes ``encoder-model.onnx``, ``xattn_kv.onnx``,
``decoder_step.onnx`` and ``vocab.txt`` with the input and output names, ranks
and dtypes ``build_onnx_canary_split_adapter`` drives. The decoder step picks
the next token from a table by two values: the decode position (the length of
``decoder_mems`` plus the new ``input_ids``) and whether the window is long,
read from both the K/V tensors and the encoder mask. A decode that loses its
memories or reads another window's K/V or mask emits other words.

Windows of at most ``SHORT_WINDOW_SECONDS`` decode to ``SHORT_WORDS`` and
detect Spanish; longer ones decode to ``LONG_WORDS`` and detect English.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from coro.backends.asr.onnx_canary_split_decoder import _KV_TENSORS

if TYPE_CHECKING:
    from pathlib import Path

SHORT_WINDOW_SECONDS = 1.0
SHORT_WORDS = ("hola", "mundo")
LONG_WORDS = ("uno", "dos", "tres")

_PROMPT_TOKENS = [
    "\u2581",
    "<|startofcontext|>",
    "<|startoftranscript|>",
    "<|emo:undefined|>",
    "<|en|>",
    "<|es|>",
    "<|pnc|>",
    "<|noitn|>",
    "<|notimestamp|>",
    "<|nodiarize|>",
    "<|endoftext|>",
]
_VOCAB = [*_PROMPT_TOKENS, *(f"\u2581{word}" for word in (*SHORT_WORDS, *LONG_WORDS))]
_TOKEN_IDS = {token: token_id for token_id, token in enumerate(_VOCAB)}
_MAX_POSITIONS = 1100
_LONG_FRAMES = 150  # 10 ms feature frames; a 1 s window has about 100
_TRANSCRIBE_PREFIX = 10
_LID_PREFIX = 3
_OPSET = [helper.make_opsetid("", 17)]
_IR_VERSION = 8  # onnx writes a newer IR version than the installed onnxruntime reads


def _decode_table() -> np.ndarray:
    """Return the next token by [long window, decode position]."""
    table = np.full((2, _MAX_POSITIONS), _TOKEN_IDS["<|endoftext|>"], dtype=np.int64)
    for row, (language, words) in enumerate((("es", SHORT_WORDS), ("en", LONG_WORDS))):
        table[row, _LID_PREFIX] = _TOKEN_IDS["<|emo:undefined|>"]
        table[row, _LID_PREFIX + 1] = _TOKEN_IDS[f"<|{language}|>"]
        for offset, word in enumerate(words):
            table[row, _TRANSCRIBE_PREFIX + offset] = _TOKEN_IDS[f"\u2581{word}"]
    return table.reshape(-1)


def _const(name: str, value: np.ndarray) -> onnx.NodeProto:
    return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(value, name))


def _encoder() -> onnx.ModelProto:
    nodes = [
        helper.make_node("Transpose", ["audio_signal"], ["encoder_embeddings"], perm=[0, 2, 1]),
        helper.make_node("ReduceMean", ["audio_signal"], ["frame_mean"], axes=[1], keepdims=0),
        helper.make_node("IsNaN", ["frame_mean"], ["frame_nan"]),
        helper.make_node("Not", ["frame_nan"], ["frame_valid"]),
        helper.make_node("Cast", ["frame_valid"], ["encoder_mask"], to=TensorProto.INT64),
    ]
    graph = helper.make_graph(
        nodes,
        "encoder",
        [
            helper.make_tensor_value_info("audio_signal", TensorProto.FLOAT, ["B", 80, "F"]),
            helper.make_tensor_value_info("length", TensorProto.INT64, ["B"]),
        ],
        [
            helper.make_tensor_value_info("encoder_embeddings", TensorProto.FLOAT, ["B", "F", 80]),
            helper.make_tensor_value_info("encoder_mask", TensorProto.INT64, ["B", "F"]),
        ],
    )
    return helper.make_model(graph, opset_imports=_OPSET, ir_version=_IR_VERSION)


def _xattn_kv() -> onnx.ModelProto:
    nodes = [
        helper.make_node("Shape", ["encoder_embeddings"], ["shape"]),
        _const("frames_axis", np.array([1], dtype=np.int64)),
        helper.make_node("Gather", ["shape", "frames_axis"], ["frames"]),
        helper.make_node("Cast", ["frames"], ["frames_float"], to=TensorProto.FLOAT),
    ]
    for index, name in enumerate(_KV_TENSORS):
        nodes.append(_const(f"scale_{index}", np.array([index + 1], dtype=np.float32)))
        nodes.append(helper.make_node("Mul", ["frames_float", f"scale_{index}"], [name]))
    graph = helper.make_graph(
        nodes,
        "xattn_kv",
        [helper.make_tensor_value_info("encoder_embeddings", TensorProto.FLOAT, ["B", "F", 80])],
        [helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in _KV_TENSORS],
    )
    return helper.make_model(graph, opset_imports=_OPSET, ir_version=_IR_VERSION)


def _decoder_step() -> onnx.ModelProto:
    kv_scale = float(sum(range(1, len(_KV_TENSORS) + 1)))
    nodes = [
        helper.make_node("Shape", ["input_ids"], ["ids_shape"]),
        helper.make_node("Shape", ["decoder_mems"], ["mems_shape"]),
        _const("axis_0", np.array([0], dtype=np.int64)),
        _const("axis_1", np.array([1], dtype=np.int64)),
        _const("axis_2", np.array([2], dtype=np.int64)),
        helper.make_node("Gather", ["ids_shape", "axis_0"], ["batch"]),
        helper.make_node("Gather", ["ids_shape", "axis_1"], ["new_positions"]),
        helper.make_node("Gather", ["mems_shape", "axis_2"], ["past_positions"]),
        helper.make_node("Add", ["past_positions", "new_positions"], ["position"]),
        helper.make_node("Sum", list(_KV_TENSORS), ["kv_total"]),
        _const("kv_scale", np.array([kv_scale], dtype=np.float32)),
        helper.make_node("Div", ["kv_total", "kv_scale"], ["kv_frames_float"]),
        helper.make_node("Cast", ["kv_frames_float"], ["kv_frames"], to=TensorProto.INT64),
        helper.make_node("ReduceSum", ["encoder_mask"], ["mask_frames"], keepdims=0),
        helper.make_node("Add", ["kv_frames", "mask_frames"], ["frames_twice"]),
        _const("long_threshold", np.array([2 * _LONG_FRAMES], dtype=np.int64)),
        helper.make_node("Greater", ["frames_twice", "long_threshold"], ["long_bool"]),
        helper.make_node("Cast", ["long_bool"], ["long"], to=TensorProto.INT64),
        _const("row_size", np.array([_MAX_POSITIONS], dtype=np.int64)),
        helper.make_node("Mul", ["long", "row_size"], ["row_start"]),
        helper.make_node("Add", ["row_start", "position"], ["table_index"]),
        _const("table", _decode_table()),
        helper.make_node("Gather", ["table", "table_index"], ["token"]),
        _const("depth", np.array(len(_VOCAB), dtype=np.int64)),
        _const("one_hot_values", np.array([0.0, 1.0], dtype=np.float32)),
        helper.make_node("OneHot", ["token", "depth", "one_hot_values"], ["one_hot"]),
        helper.make_node("Unsqueeze", ["one_hot", "axis_1"], ["one_hot_3d"]),
        _const("vocab_size", np.array([len(_VOCAB)], dtype=np.int64)),
        helper.make_node(
            "Concat", ["batch", "new_positions", "vocab_size"], ["logits_shape"], axis=0
        ),
        helper.make_node("Expand", ["one_hot_3d", "logits_shape"], ["logits"]),
        _const("pads_before", np.zeros(6, dtype=np.int64)),
        _const("pads_after", np.zeros(1, dtype=np.int64)),
        helper.make_node(
            "Concat", ["pads_before", "new_positions", "pads_after"], ["pads"], axis=0
        ),
        _const("pad_value", np.array(1.0, dtype=np.float32)),
        helper.make_node("Pad", ["decoder_mems", "pads", "pad_value"], ["decoder_hidden_states"]),
    ]
    inputs = [
        helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["B", "T"]),
        helper.make_tensor_value_info("encoder_mask", TensorProto.INT64, ["B", "F"]),
        helper.make_tensor_value_info("decoder_mems", TensorProto.FLOAT, [2, "B", "P", 4]),
        *(helper.make_tensor_value_info(name, TensorProto.FLOAT, [1]) for name in _KV_TENSORS),
    ]
    outputs = [
        helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["B", "T", len(_VOCAB)]),
        helper.make_tensor_value_info("decoder_hidden_states", TensorProto.FLOAT, [2, "B", "Q", 4]),
    ]
    graph = helper.make_graph(nodes, "decoder_step", inputs, outputs)
    return helper.make_model(graph, opset_imports=_OPSET, ir_version=_IR_VERSION)


def write_tiny_canary_split(directory: Path) -> Path:
    """Write the tiny split Canary artifact directory into ``directory`` and return it."""
    onnx.save(_encoder(), directory / "encoder-model.onnx")
    onnx.save(_xattn_kv(), directory / "xattn_kv.onnx")
    onnx.save(_decoder_step(), directory / "decoder_step.onnx")
    with (directory / "vocab.txt").open("w", encoding="utf-8") as vocab:
        for token_id, token in enumerate(_VOCAB):
            vocab.write(f"{token} {token_id}\n")
        vocab.write(f"<blk> {len(_VOCAB)}\n")
    return directory
