"""The window key of the ASR window cache: one window's request inputs under a fingerprint."""

from __future__ import annotations

import hashlib

from coro.cache.language_key import normalise_language


def window_key(
    pcm: bytes,
    *,
    fingerprint: str,
    language: str | None,
    prompt: str | None,
    language_key: str | None = None,
) -> str:
    """Return the cache key for one ASR Windowing window.

    ``prompt`` is only meaningful for a backend that honours it; callers pass
    ``None`` for one that does not, which gives independent per-window keys so a
    missing window stays local instead of invalidating its neighbours.

    Args:
        pcm: Canonical PCM bytes of the window (s16le mono 16 kHz).
        fingerprint: Digest from :func:`asr_fingerprint`.
        language: Language value as supplied by the request surface.
        prompt: Carried prompt, or ``None`` when the backend ignores it.
        language_key: Pre-resolved key form of the language, for a backend
            that reduces a locale to a base subtag and/or resolves an absent
            language to its own fallback (see ``coro/cache/adapter.py``'s
            ``CachingASRAdapter``, which derives this from the wrapped
            backend's ``fallback_language`` when it has one). ``None`` (the
            default) keeps today's plain :func:`normalise_language` form.

    Returns:
        A hex digest identifying this window under this configuration.

    """
    digest = hashlib.blake2b(digest_size=32)
    digest.update(fingerprint.encode("utf-8"))
    digest.update(b"\x00lang\x00")
    digest.update(
        (language_key if language_key is not None else normalise_language(language)).encode("utf-8")
    )
    digest.update(b"\x00prompt\x00")
    if prompt is not None:
        digest.update(prompt.encode("utf-8"))
    digest.update(b"\x00pcm\x00")
    digest.update(pcm)
    return digest.hexdigest()
