"""The bounded prompt an ASR Adapter receives from text decoded before it."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    from coro.core.models import TranscriptToken

PROMPT_TOKEN_LIMIT = 50
PROMPT_CHAR_LIMIT = 200


def bounded_prompt(tokens: Sequence[TranscriptToken], *, prefix: str = "") -> str:
    """Return ``prefix`` followed by the text of the last tokens, cut to the prompt limits.

    Args:
        tokens: Tokens decoded before the call the prompt is for, oldest first.
            Only the last ``PROMPT_TOKEN_LIMIT`` are used.
        prefix: Text placed before the tokens' text.

    Returns:
        The last ``PROMPT_CHAR_LIMIT`` characters of the joined text.

    """
    recent = tokens[-PROMPT_TOKEN_LIMIT:]
    return (prefix + "".join(token.text for token in recent))[-PROMPT_CHAR_LIMIT:]
