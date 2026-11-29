"""One ``recognize_batch`` call over the clips of an onnx-canary-split request."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    import numpy.typing as npt


class SplitCanaryAsr(Protocol):
    """The split-decode ``NemoConformerAED`` surface the adapter calls."""

    language_token_ids: dict[str, int]

    def recognize_batch(
        self,
        waveforms: npt.NDArray[np.float32],
        waveforms_len: npt.NDArray[np.int64],
        /,
        **kwargs: object,
    ) -> Iterator[object]:
        """Recognize a waveform batch, one result per waveform."""
        ...


def decode_batch(
    asr: SplitCanaryAsr, audios: list[npt.NDArray[np.float32]], language: str
) -> list[tuple[str, bool]]:
    """Decode the non-empty clips with one ``recognize_batch`` call.

    Returns each clip's stripped text and whether its decode hit the cap, as
    the split decoder's ``decode_cap_hits`` reports it for this thread. An
    empty clip gives no text and is not decoded: Canary decodes no audio to a
    word loop up to its cap.
    """
    decoded: list[tuple[str, bool]] = [("", False)] * len(audios)
    rows = [row for row, audio in enumerate(audios) if len(audio)]
    if not rows:
        return decoded
    lengths = np.array([len(audios[row]) for row in rows], dtype=np.int64)
    batch = np.zeros((len(rows), int(lengths.max())), dtype=np.float32)
    for index, row in enumerate(rows):
        batch[index, : len(audios[row])] = audios[row]
    results = list(asr.recognize_batch(batch, lengths, language=language))
    # Test doubles of the model may not report cap hits; none of their items hit one.
    report = getattr(asr, "decode_cap_hits", None)
    cap_hits: list[bool] = report() if callable(report) else []
    for index, (row, result) in enumerate(zip(rows, results, strict=True)):
        hit = index < len(cap_hits) and cap_hits[index]
        decoded[row] = ((getattr(result, "text", "") or "").strip(), hit)
    return decoded
