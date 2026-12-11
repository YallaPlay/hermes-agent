"""A flushed user row keeps its pasted images: bytes in the transcript image cache, refs in display_metadata.

The stored text collapses each image part to ``[screenshot]`` (``_durable_content``); without a
reference beside it the bytes are gone once the 24h inbound-media sweep runs.
"""
import base64
import types
from pathlib import Path

import pytest

from agent.session_persistence import _db_flush_row
from gateway.platforms.base_history_images import HISTORY_IMAGE_SUBDIR, history_image_refs

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/AF+71kAAAAASUVORK5CYII=")
PNG_DATA_URL = "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode()


@pytest.fixture(autouse=True)
def image_cache(tmp_path, monkeypatch):
    monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "images")
    return tmp_path / "images"


def _agent():
    return types.SimpleNamespace(_persist_user_message_override=None, _persist_user_message_timestamp=None)


def _user_msg(*parts):
    return {"role": "user", "content": [{"type": "text", "text": "what is this?"}, *parts]}


def test_flush_row_caches_image_and_references_it(image_cache):
    msg = _user_msg({"type": "image_url", "image_url": {"url": PNG_DATA_URL}})
    row = _db_flush_row(_agent(), msg, True)
    assert row["content"] == "what is this?\n[screenshot]"
    refs = row["display_metadata"]["images"]
    assert len(refs) == 1 and refs[0]["mimeType"] == "image/png" and refs[0]["bytes"] == len(PNG_BYTES)
    path = Path(refs[0]["path"])
    assert path.parent == image_cache / HISTORY_IMAGE_SUBDIR
    assert path.read_bytes() == PNG_BYTES


def test_refs_ride_on_the_live_message_so_a_reflush_reuses_them(image_cache):
    msg = _user_msg({"type": "image_url", "image_url": {"url": PNG_DATA_URL}})
    first = _db_flush_row(_agent(), msg, True)["display_metadata"]
    again = _db_flush_row(_agent(), msg, False)["display_metadata"]
    assert again == first
    assert len(list((image_cache / HISTORY_IMAGE_SUBDIR).iterdir())) == 1


def test_existing_display_metadata_is_merged_not_replaced():
    msg = _user_msg({"type": "image_url", "image_url": {"url": PNG_DATA_URL}})
    msg["display_metadata"] = {"typed_ask": "what is this?"}
    meta = _db_flush_row(_agent(), msg, True)["display_metadata"]
    assert meta["typed_ask"] == "what is this?" and len(meta["images"]) == 1


@pytest.mark.parametrize("part", [
    {"type": "input_image", "image_url": PNG_DATA_URL},
    {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                 "data": base64.b64encode(PNG_BYTES).decode()}},
])
def test_other_provider_image_part_shapes(part):
    assert [ref["mimeType"] for ref in history_image_refs([part])] == ["image/png"]


@pytest.mark.parametrize("url", ["https://example.com/shot.png", "data:image/png;base64,!!!!",
                                 "data:image/png;base64,", "data:text/html;base64,PGh0bWw+"])
def test_undecodable_or_remote_images_get_no_reference(url):
    msg = _user_msg({"type": "image_url", "image_url": {"url": url}})
    row = _db_flush_row(_agent(), msg, True)
    assert row["display_metadata"] is None
    assert row["content"] == "what is this?\n[screenshot]"


def test_non_image_bytes_are_refused():
    html = "data:image/png;base64," + base64.b64encode(b"<html>error</html>").decode()
    assert history_image_refs([{"type": "image_url", "image_url": {"url": html}}]) == []


def test_cache_failure_never_fails_the_flush(monkeypatch):
    def boom(*_a, **_kw):
        raise OSError("disk full")
    monkeypatch.setattr("gateway.platforms.base_history_images.cache_history_image_from_bytes", boom)
    row = _db_flush_row(_agent(), _user_msg({"type": "image_url", "image_url": {"url": PNG_DATA_URL}}), True)
    assert row["display_metadata"] is None and row["content"] == "what is this?\n[screenshot]"


def test_text_rows_and_other_roles_are_untouched(image_cache):
    assert _db_flush_row(_agent(), {"role": "user", "content": "hi"}, True)["display_metadata"] is None
    assistant = {"role": "assistant", "content": [{"type": "image_url", "image_url": {"url": PNG_DATA_URL}}]}
    assert _db_flush_row(_agent(), assistant, False)["display_metadata"] is None
    assert not (image_cache / HISTORY_IMAGE_SUBDIR).exists()


def test_flush_caches_in_the_agents_own_profile_home(tmp_path, image_cache):
    """One gateway serves many profiles: with no bound home, an agent flushing off the turn thread
    caches into the profile that owns its store, not the launch profile's cache."""
    home = tmp_path / "profiles" / "alice"
    agent = _agent()
    agent._session_db = types.SimpleNamespace(db_path=home / "state.db")
    msg = _user_msg({"type": "image_url", "image_url": {"url": PNG_DATA_URL}})
    path = Path(_db_flush_row(agent, msg, True)["display_metadata"]["images"][0]["path"])
    assert path.parent == home / "cache" / "images" / HISTORY_IMAGE_SUBDIR
    assert not (image_cache / HISTORY_IMAGE_SUBDIR).exists()
