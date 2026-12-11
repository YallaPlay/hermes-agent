"""Replayed user rows carry their stored images as ACP image blocks (``_history_replay_updates``).

Shared by the in-process adapter and the gateway ``session/load`` replay (``gateway_rewind.replay_updates``).
"""
import base64
import json
import os

import pytest
from acp.schema import ImageContentBlock, TextContentBlock

from acp_adapter.gateway_rewind import replay_updates
from acp_adapter.server import _history_replay_updates
from gateway.platforms.base_history_images import cache_history_image_from_bytes

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/AF+71kAAAAASUVORK5CYII=")


@pytest.fixture(autouse=True)
def image_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "cache" / "images")
    return tmp_path / "cache" / "images"


def _row(*refs, **extra):
    return {"role": "user", "content": "This is the orange rooms\n[screenshot]",
            "display_metadata": {"images": list(refs)}, **extra}


def _user_blocks(history):
    return [u.content for u in _history_replay_updates(history) if u.session_update == "user_message_chunk"]


def test_stored_image_replays_after_its_text():
    path = cache_history_image_from_bytes(PNG_BYTES, ".png")
    blocks = _user_blocks([_row({"path": path, "mimeType": "image/png"}), {"role": "assistant", "content": "ok"}])
    assert isinstance(blocks[0], TextContentBlock)
    assert isinstance(blocks[1], ImageContentBlock)
    assert blocks[1].mime_type == "image/png" and base64.b64decode(blocks[1].data) == PNG_BYTES


def test_display_metadata_as_stored_json_string():
    path = cache_history_image_from_bytes(PNG_BYTES, ".png")
    row = _row()
    row["display_metadata"] = json.dumps({"images": [{"path": path, "mimeType": "image/png"}]})
    assert isinstance(_user_blocks([row])[1], ImageContentBlock)


def test_image_chunk_carries_the_row_timestamp():
    path = cache_history_image_from_bytes(PNG_BYTES, ".png")
    updates = list(_history_replay_updates([_row({"path": path}, timestamp=1_700_000_000.0)]))
    assert updates[1].field_meta["hermes"]["timestamp"].startswith("2023-11-14")


def test_gateway_replay_stamps_image_chunks_like_their_text_chunk():
    """``historyIndex`` (edit-and-resend coordinate) rides on every chunk of the user turn, images included."""
    path = cache_history_image_from_bytes(PNG_BYTES, ".png")
    pairs = list(replay_updates([{"role": "assistant", "content": "hi"}, _row({"path": path})]))
    user = [(u, meta) for u, meta in pairs if u.session_update == "user_message_chunk"]
    assert [type(u.content).__name__ for u, _ in user] == ["TextContentBlock", "ImageContentBlock"]
    assert user[0][1] == user[1][1]


def test_expired_image_leaves_only_the_text():
    path = cache_history_image_from_bytes(PNG_BYTES, ".png")
    os.unlink(path)
    blocks = _user_blocks([_row({"path": path})])
    assert [type(b) for b in blocks] == [TextContentBlock]


def test_reference_outside_an_image_cache_is_not_read(tmp_path):
    """display_metadata is data: a row naming an arbitrary file must not exfiltrate it to the editor."""
    secret = tmp_path / "img_secret.png"
    secret.write_bytes(PNG_BYTES)
    for ref in ({"path": str(secret)}, {"path": "relative/img_x.png"}, {"url": "https://example.com/x.png"}, "nope"):
        assert [type(b) for b in _user_blocks([_row(ref)])] == [TextContentBlock]


def test_non_image_file_in_the_cache_is_skipped(image_cache):
    bogus = image_cache / "history" / "img_bogus.png"
    bogus.parent.mkdir(parents=True, exist_ok=True)
    bogus.write_bytes(b"<html>not an image</html>")
    assert [type(b) for b in _user_blocks([_row({"path": str(bogus)})])] == [TextContentBlock]


def test_per_row_budget_caps_replayed_bytes(monkeypatch):
    monkeypatch.setattr("acp_adapter.server._MAX_HISTORY_IMAGES_BYTES", len(PNG_BYTES) + 10)
    first = cache_history_image_from_bytes(PNG_BYTES, ".png")
    second = cache_history_image_from_bytes(PNG_BYTES + b"\0", ".png")
    images = [b for b in _user_blocks([_row({"path": first}, {"path": second})]) if isinstance(b, ImageContentBlock)]
    assert len(images) == 1


def test_rows_without_images_replay_unchanged():
    blocks = _user_blocks([{"role": "user", "content": "plain"}])
    assert [type(b) for b in blocks] == [TextContentBlock]
