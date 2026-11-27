"""ONNX Runtime I/O binding for the split Canary decode loop on a device.

With plain ``InferenceSession.run`` every decode step sends the 16
cross-attention K/V tensors and the growing ``decoder_mems`` from host memory
and returns both outputs to it. Here the K/V tensors and the encoder mask are
bound once per window, ``decoder_mems`` stays a device ``OrtValue`` from one
step to the next, and only the logits return to the host for the greedy
argmax. On one 8 GB laptop GPU this took the fp32 decode loop of a 30 s window
from 1.498 s to 0.507 s; see issue 153 / 12 and its evidence in
``.scratch/canary-speed-alignment/08-canary-speed-and-alignment-failures.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import onnxruntime as rt

BINDING_DEVICES: Final[dict[str, str]] = {"CUDAExecutionProvider": "cuda"}
"""ONNX Runtime device type to bind on, by the first provider of a session.

A decoder step session whose first provider is not listed (CPU, and the INT8
retry decoder step) keeps the plain ``run`` path.
"""


@dataclass(frozen=True)
class Device:
    """An ONNX Runtime device: its type (``"cuda"``) and its id."""

    type: str
    id: int


def binding_device(session: rt.InferenceSession) -> Device | None:
    """Return the device to bind ``session``'s decode state on, or None for plain ``run``."""
    provider = session.get_providers()[0]
    device_type = BINDING_DEVICES.get(provider)
    if device_type is None:
        return None
    options = session.get_provider_options().get(provider, {})
    return Device(device_type, int(options.get("device_id", 0)))


class DeviceMemory:
    """``decoder_mems`` kept on the device between two decode steps.

    The inherited ``NemoConformerAED._decoding`` loop and the auto-LID probe
    read only ``shape`` and pass the value back to the next ``_decode`` call.
    """

    def __init__(self, value: rt.OrtValue) -> None:
        self.value = value
        self.shape: tuple[int, ...] = tuple(value.shape())


class WindowBinding:
    """The decoder step I/O binding of one window, with K/V and encoder mask bound once."""

    def __init__(
        self,
        xattn_kv: rt.InferenceSession,
        decoder_step: rt.InferenceSession,
        kv_names: Sequence[str],
        device: Device,
        encoder_embeddings: np.ndarray,
        encoder_mask: np.ndarray,
    ) -> None:
        """Compute the window's K/V tensors on ``device`` and bind them to ``decoder_step``."""
        import onnxruntime as rt

        kv_binding = xattn_kv.io_binding()
        kv_binding.bind_cpu_input("encoder_embeddings", np.ascontiguousarray(encoder_embeddings))
        for name in kv_names:
            kv_binding.bind_output(name, device.type, device.id)
        xattn_kv.run_with_iobinding(kv_binding)

        self._session = decoder_step
        self._device = device
        self._binding = decoder_step.io_binding()
        for name, value in zip(kv_names, kv_binding.get_outputs(), strict=True):
            self._binding.bind_ortvalue_input(name, value)
        self._mask = rt.OrtValue.ortvalue_from_numpy(
            np.ascontiguousarray(encoder_mask), device.type, device.id
        )
        self._binding.bind_ortvalue_input("encoder_mask", self._mask)

    def step(
        self, input_ids: np.ndarray, decoder_mems: np.ndarray | DeviceMemory
    ) -> tuple[np.ndarray, DeviceMemory]:
        """Run one decoder step; return host logits and device ``decoder_mems``."""
        binding = self._binding
        binding.bind_cpu_input("input_ids", np.ascontiguousarray(input_ids))
        if isinstance(decoder_mems, DeviceMemory):
            binding.bind_ortvalue_input("decoder_mems", decoder_mems.value)
        else:
            binding.bind_cpu_input("decoder_mems", np.ascontiguousarray(decoder_mems))
        binding.bind_output("logits", "cpu")
        binding.bind_output("decoder_hidden_states", self._device.type, self._device.id)
        self._session.run_with_iobinding(binding)
        logits, memory = binding.get_outputs()
        return logits.numpy(), DeviceMemory(memory)
