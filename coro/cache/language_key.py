"""Key forms of a request language for the ASR window cache."""

from __future__ import annotations


def normalise_language(language: str | None) -> str:
    """Return a canonical language value for key derivation.

    The three surfaces disagree today: one validates and strips, one forwards
    the raw string, one coerces empty to absent. Normalising here means
    equivalent spellings share an entry. This affects key derivation only —
    never what is passed to the model — so it cannot change a prediction.

    Args:
        language: Language value as supplied by a request surface.

    Returns:
        The lowercased, stripped language, with underscores folded to hyphens,
        or ``""`` when absent or blank.

    """
    if language is None:
        return ""
    return language.strip().lower().replace("_", "-")


def base_language(language: str | None) -> str:
    """Reduce a normalised language to its base subtag (``es-US`` -> ``es``).

    The key-form half of what a base-subtag-resolving backend (onnx-canary-split)
    decodes with: that backend's adapter resolves ``es-US`` and ``es`` to the
    same ``<|es|>`` prefix token, so its cache keys must collapse the same way.
    """
    normalised = normalise_language(language)
    return normalised.split("-")[0] if normalised else ""


def resolved_language_key(language: str | None, *, fallback_language: str) -> str:
    """Return the key form of a language for a base-subtag-resolving backend.

    Such a backend also decodes an absent request language with its configured
    fallback, so ``language=None`` must key identically to naming that
    fallback. Pure string work -- no model is needed, so the lazy adapter path
    still derives keys without loading one.

    Args:
        language: Language value as supplied by a request surface.
        fallback_language: The backend's ``asr_fallback_language``.

    Returns:
        The base subtag of the language, or of the fallback when absent.

    """
    return base_language(language) or base_language(fallback_language)
