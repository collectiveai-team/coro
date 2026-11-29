"""Word alignment with the CTC model bundled in NVIDIA's Canary checkpoint."""

from __future__ import annotations

import sys
import tarfile
from math import isfinite
from tempfile import TemporaryDirectory
from threading import Lock
from typing import TYPE_CHECKING, Protocol

from coro.backends.asr.ctc_viterbi import check_ctc_frame_budget
from coro.core.logger import get_logger
from coro.core.models import TranscriptToken

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np
    import numpy.typing as npt
    from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis

CANARY_CTC_REVISION = "d455706339a6b32e1aa40f82c713a482a0c938e2"
_ARCHIVE_NAME = "canary-1b-v2.nemo"
_CONFIG = "timestamps_asr_model_config.yaml"
_WEIGHTS = "timestamps_asr_model_weights.ckpt"
# The auxiliary config refers to these archive entries by their full names.
_ARTIFACTS = {
    _CONFIG,
    _WEIGHTS,
    "241aa2c5e2bf4e448725c04a1ee5a00b_tokenizer.model",
    "5640ba46de3f4c699d991b1fd9bde0d4_vocab.txt",
    "2a7ae133a5024390b7554d587d0cf637_tokenizer.vocab",
}
_SAMPLE_RATE = 16000
# NeMo pads shorter inputs to this length on both sides, which shifts every
# returned time later than the original audio (see _right_padded).
_MIN_CTC_SAMPLES = _SAMPLE_RATE
CTC_INPUT_PADDING = "right-pad-1s"
"""Identifies how short inputs reach the CTC model; part of the cache fingerprint."""
logger = get_logger(__name__)


class CanaryWordAligner(Protocol):
    """Align Canary's words to the original audio window."""

    def align(self, audio: npt.NDArray[np.float32], text: str) -> list[TranscriptToken]:
        """Return the original words with start and end times in seconds."""
        ...


class NemoCanaryWordAligner:
    """Use NeMo's forced alignment without loading NeMo's Canary decoder."""

    def __init__(self, model: object) -> None:
        self._model = model
        self._lock = Lock()

    def align(self, audio: npt.NDArray[np.float32], text: str) -> list[TranscriptToken]:
        """Align one window; NeMo's transcribe flow mutates shared model state.

        The frame budget is the CTC model's output length for the input it
        hears, without batch padding. For a window shorter than 1 s that input
        includes the trailing silence of ``_right_padded``: those frames are
        real model input that Viterbi may use, and ``_aligned_words`` already
        rejects a word that starts after the window ends. Counting only the
        window's own frames would reject alignments that succeed today.

        Raises:
            ValueError: The text needs more CTC frames than the window has, or
                NeMo's word times do not cover every word of the text.

        """
        from nemo.collections.asr.parts.utils.rnnt_utils import Hypothesis
        from nemo.collections.asr.parts.utils.timestamp_utils import (
            get_forced_aligned_timestamps_with_external_model,
        )

        hypothesis = Hypothesis(score=0.0, y_sequence=[], text=text)
        with self._lock:
            emissions = self._emissions(_right_padded(audio))
            check_ctc_frame_budget(_viterbi_labels(self._model, text), len(emissions.y_sequence))
            get_forced_aligned_timestamps_with_external_model(
                # With has_hypotheses NeMo reads emissions, but annotates only audio.
                audio=[emissions],  # pyrefly: ignore[bad-argument-type]
                external_ctc_model=self._model,
                main_model_predictions=[hypothesis],
                batch_size=1,
                timestamp_type="word",
                has_hypotheses=True,
                verbose=False,
            )
        timestamps = hypothesis.timestamp
        if not isinstance(timestamps, dict) or "word" not in timestamps:
            raise ValueError("Canary CTC alignment did not return word times")
        return _aligned_words(text, timestamps["word"], len(audio) / _SAMPLE_RATE)

    def _emissions(self, audio: npt.NDArray[np.float32]) -> Hypothesis:
        """Run the CTC model once; ``y_sequence`` holds one row of log probs per frame."""
        hypotheses = self._model.transcribe(  # pyrefly: ignore[missing-attribute]
            [audio],
            return_hypotheses=True,
            batch_size=1,
            verbose=False,
        )
        # Hybrid models return (best, all) hypotheses.
        if isinstance(hypotheses, tuple):
            hypotheses = hypotheses[0]
        return hypotheses[0]


def _viterbi_labels(model: object, text: str) -> list[int]:
    """Return the token ids NeMo's Viterbi aligns ``text`` to, without its blanks.

    NeMo's ``get_utt_obj`` replaces the target with a lone blank when the text
    has more tokens than frames; an unbounded frame count keeps the full target
    so ``check_ctc_frame_budget`` sees it.
    """
    from nemo.collections.asr.parts.utils.aligner_utils import get_utt_obj

    target = get_utt_obj(
        text=" ".join(text.split()),
        T=sys.maxsize,
        model=model,  # pyrefly: ignore[bad-argument-type]
        segment_separators=None,  # pyrefly: ignore[bad-argument-type]
        word_separator=" ",
    )
    return target.token_ids_with_blanks[1::2]


def _right_padded(audio: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Pad a short window with trailing silence so time zero stays at its first sample.

    NeMo's own minimum-length padding is split before and after the audio, so
    its word times start late by the leading half and can fall past the end of
    the original window.
    """
    import numpy as np

    missing = _MIN_CTC_SAMPLES - len(audio)
    return np.pad(audio, (0, missing)) if missing > 0 else audio


def _aligned_words(
    text: str, stamps: list[dict[str, str | float]], duration: float
) -> list[TranscriptToken]:
    """Reject partial or invalid matches instead of silently changing the transcript."""
    words = text.split()
    if words != [stamp["word"] for stamp in stamps]:
        raise ValueError("Canary CTC alignment did not match all transcript words")
    tokens: list[TranscriptToken] = []
    previous_end = 0.0
    for word, stamp in zip(words, stamps, strict=True):
        start, end = float(stamp["start"]), float(stamp["end"])
        if not (isfinite(end) and previous_end <= start < end and start < duration):
            raise ValueError("Canary CTC alignment returned invalid word times")
        # The last encoder frame may extend past the end of the audio.
        end = min(end, duration)
        tokens.append(TranscriptToken(start=start, end=end, text=" " + word))
        previous_end = end
    return tokens


def _extract_ctc(archive: str, destination: str) -> None:
    """Extract the bundled aligner config, weights and tokenizer artifacts."""
    with tarfile.open(archive, mode="r:*") as bundle:
        members = [
            member
            for member in bundle.getmembers()
            if member.isfile() and member.name.removeprefix("./") in _ARTIFACTS
        ]
        names = {member.name.removeprefix("./") for member in members}
        if missing := _ARTIFACTS - names:
            raise ValueError(f"Canary checkpoint is missing CTC artifacts: {sorted(missing)}")
        bundle.extractall(destination, members=members, filter="data")


def _restore_ctc(directory: str, device: str) -> object:
    """Restore only the auxiliary CTC model from the extracted directory."""
    import torch
    from nemo.collections.asr.models import ASRModel
    from nemo.core.connectors.save_restore_connector import SaveRestoreConnector

    connector = SaveRestoreConnector()
    connector.model_extracted_dir = directory
    connector.model_config_yaml = _CONFIG
    connector.model_weights_ckpt = _WEIGHTS
    model = ASRModel.restore_from(
        restore_path=directory,
        map_location=torch.device("cpu"),
        save_restore_connector=connector,
    )
    return model.eval().to(device)


def _alignment_device(providers: Sequence[str] | None) -> str:
    """Match the CPU or CUDA execution providers enabled for Canary."""
    import onnxruntime

    available = onnxruntime.get_available_providers()
    enabled = set(providers or available).intersection(available)
    return "cuda" if enabled & {"CUDAExecutionProvider", "TensorrtExecutionProvider"} else "cpu"


def build_canary_word_aligner(
    *, providers: Sequence[str] | None, hf_token: str | None
) -> CanaryWordAligner:
    """Load the pinned NVIDIA CTC aligner once at server startup."""
    from huggingface_hub import hf_hub_download

    device = _alignment_device(providers)
    logger.info("Loading Canary CTC aligner from NVIDIA's checkpoint (device=%s).", device)
    archive = hf_hub_download(
        repo_id="nvidia/canary-1b-v2",
        filename=_ARCHIVE_NAME,
        revision=CANARY_CTC_REVISION,
        token=hf_token,
    )
    with TemporaryDirectory(prefix="coro-canary-ctc-") as directory:
        _extract_ctc(archive, directory)
        model = _restore_ctc(directory, device)
    return NemoCanaryWordAligner(model)
