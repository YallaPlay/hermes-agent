"""Transcript image cache: images a persisted user message referenced, kept on the session schedule.

Inbound platform media is transient, and the hourly ``cleanup_image_cache`` removes it after 24 hours.
An image that a stored transcript row names in ``display_metadata["images"]`` is part of session
history: a reloaded session rebuilds its bubbles from these files, so they live in the ``history/``
subdirectory of the image cache (the flat sweep only unlinks regular files at the top level) and
expire with ``sessions.retention_days`` in ``session_retention.run_auto_prune_and_vacuum``, which runs
only when ``sessions.auto_prune`` is on. One gateway serves many profiles, so writers and the sweep
name the owning profile's home; ``None`` means the active (bound) profile.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import logging
import os
import re
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

HISTORY_IMAGE_SUBDIR = "history"
_DATA_URL_RE = re.compile(r"data:(?P<mime>image/[\w.+-]+)?;base64,(?P<payload>.*)\Z", re.DOTALL)
# ``display_metadata`` key holding a user row's ordered image references (``path``, ``mimeType``, ``bytes``).
DISPLAY_METADATA_IMAGES_KEY = "images"
_MIME_BY_SUFFIX = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
                   ".webp": "image/webp", ".bmp": "image/bmp"}
EXT_BY_MIME = {mime: ext for ext, mime in reversed(_MIME_BY_SUFFIX.items())}


def _history_image_dir(home: Optional[Path]) -> Path:
    """``<home's image cache>/history`` (the same legacy-aware resolver as the inbound image cache),
    or the active profile's when *home* is None. Resolved only, never created."""
    from gateway.platforms.base import get_image_cache_dir
    from hermes_constants import get_hermes_dir
    root = get_image_cache_dir() if home is None else get_hermes_dir("cache/images", "image_cache", home=Path(home))
    return root / HISTORY_IMAGE_SUBDIR


def get_history_image_cache_dir(home: Optional[Path] = None) -> Path:
    """The profile's transcript image cache directory (*home*, else the active profile's), created owner-only."""
    from gateway.platforms.base import _secure_media_cache_dir
    directory = _history_image_dir(home)
    _secure_media_cache_dir(directory)
    return directory


def cache_history_image_from_bytes(data: bytes, ext: str = ".png", *, home: Optional[Path] = None) -> str:
    """Save a transcript-referenced image and return its absolute path.

    Same checks as ``cache_image_from_bytes`` (size cap, magic-byte sniff). The name is the content
    digest, so a row flushed twice (a compaction copy) reuses one file; reuse refreshes its mtime,
    because retention is measured from the newest row that names it.
    """
    from gateway.platforms.base import _looks_like_image, _write_cache_file, validate_inbound_media_size
    validate_inbound_media_size(len(data), media_type="image")
    if not _looks_like_image(data):
        snippet = data[:80].decode("utf-8", errors="replace")
        raise ValueError(f"Refusing to cache non-image data as {ext} (starts with: {snippet!r})")
    directory = get_history_image_cache_dir(home)
    path = directory / f"img_{hashlib.sha256(data).hexdigest()[:32]}{ext}"
    try:
        if path.is_file() and path.stat().st_size == len(data):
            os.utime(path)
            return str(path)
    except OSError:
        pass
    written = Path(_write_cache_file(directory, "tmp", ext, data))
    os.replace(written, path)
    return str(path)


def _part_image_bytes(part: Any) -> Optional[tuple[bytes, str]]:
    """``(bytes, mime)`` of an inline base64 image content part (chat ``image_url``, Responses
    ``input_image`` or Anthropic ``image`` source), else None (remote URLs, malformed data)."""
    url = part.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    source = part.get("source")
    if not isinstance(url, str) and isinstance(source, dict) and isinstance(source.get("data"), str):
        data = source["data"]
        url = data if data.startswith("data:") else f"data:{source.get('media_type') or 'image/png'};base64,{data}"
    match = _DATA_URL_RE.match(url) if isinstance(url, str) else None
    if match is None:
        return None
    try:
        data = base64.b64decode(match["payload"], validate=True)
    except (binascii.Error, ValueError):
        return None
    return (data, match["mime"] or "image/png") if data else None


def history_image_refs(content: Any, *, home: Optional[Path] = None) -> list[dict[str, Any]]:
    """Cache the inline images of a user row's content parts in *home*'s transcript image cache
    (None: the active profile's); returns their references in order.

    An image that cannot be decoded or cached contributes no reference (its ``[screenshot]``
    placeholder in the stored text is unchanged). Never raises: a display-only reference must not
    fail a transcript flush.
    """
    refs: list[dict[str, Any]] = []
    if not isinstance(content, list):
        return refs
    for part in content:
        if not isinstance(part, dict) or part.get("type") not in ("image", "image_url", "input_image"):
            continue
        decoded = _part_image_bytes(part)
        if decoded is None:
            continue
        data, mime = decoded
        try:
            path = cache_history_image_from_bytes(data, EXT_BY_MIME.get(mime.lower(), ".png"), home=home)
        except (OSError, ValueError) as exc:
            logger.debug("History image not cached (%s): %s", mime, exc)
            continue
        refs.append({"path": path, "mimeType": mime, "bytes": len(data)})
    return refs


def _in_image_cache(path: Path) -> bool:
    """Is *path* an ``img_*`` file directly in an image cache dir or in its ``history/`` subdir?

    Shape-based, not tied to the reading process's home: the editor's ACP process and the gateway
    profile can have different homes, and rows written before this port name another profile's cache.
    """
    base = path.parent.parent if path.parent.name == HISTORY_IMAGE_SUBDIR else path.parent
    in_cache = (base.name == "images" and base.parent.name == "cache") or base.name == "image_cache"
    return in_cache and path.name.startswith("img_")


def history_image_bytes(ref: Any, *, max_bytes: int) -> Optional[tuple[bytes, str]]:
    """``(bytes, mime)`` for one stored image reference, or None. Never raises.

    ``display_metadata`` is data, so a reference is read only when it resolves to an image file in
    an image cache, within *max_bytes*, and starting with image magic bytes. A missing (expired)
    file, a remote ``url`` reference (replay does no network I/O) and anything else yield None.
    """
    from gateway.platforms.base import _looks_like_image
    raw = ref.get("path") if isinstance(ref, dict) else None
    if not isinstance(raw, str) or not os.path.isabs(raw):
        return None
    try:
        path = Path(raw).resolve(strict=True)
        if not _in_image_cache(path) or not path.is_file():
            return None
        size = path.stat().st_size
        if size <= 0 or size > max_bytes:
            return None
        data = path.read_bytes()
    except (OSError, RuntimeError, ValueError):
        return None
    if not _looks_like_image(data):
        return None
    mime = ref.get("mimeType")
    if not isinstance(mime, str) or not mime.startswith("image/"):
        mime = _MIME_BY_SUFFIX.get(path.suffix.lower(), "image/png")
    return data, mime


def cleanup_history_image_cache(max_age_days: int, *, home: Optional[Path] = None) -> int:
    """Delete *home*'s transcript images (None: the active profile's) not written or re-referenced
    within *max_age_days*; returns the count removed. Never raises.

    Age is the file's mtime: the content-addressed write refreshes it whenever a flushed row names
    the same bytes again, so a file is "still referenced" while some row within the window cached it.
    A non-positive age keeps everything: ``retention_days: 0`` prunes ended sessions at once, but a
    live session's images must survive it.
    """
    from utils.files import unlink_files_older_than
    if max_age_days <= 0:
        return 0
    return unlink_files_older_than(_history_image_dir(home), "img_*", max_age_days * 86400)
