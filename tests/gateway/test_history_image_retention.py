"""Transcript-referenced images expire on the SESSION schedule, not 24h.

Inbound platform media (Discord/Slack attachments) is transient and correctly swept after 24h.
Images a persisted transcript points at are not: a session reload rebuilds its bubbles from those
files, so a 24h sweep would rot live transcripts into dead ``[screenshot]`` placeholders. They live
under ``<image cache>/history/`` and are swept with ``sessions.retention_days``, per profile home.
"""
import base64
import os
import time
from pathlib import Path

import pytest

from gateway.platforms.base import cleanup_image_cache, get_image_cache_dir
from gateway.platforms.base_history_images import (
    HISTORY_IMAGE_SUBDIR,
    cache_history_image_from_bytes,
    cleanup_history_image_cache,
    get_history_image_cache_dir,
)

PNG_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8AAAwAB/AF+71kAAAAASUVORK5CYII=")


@pytest.fixture(autouse=True)
def image_cache(tmp_path, monkeypatch):
    """Point the active profile's image cache at a tmp dir (getters honor a monkeypatched constant)."""
    monkeypatch.setattr("gateway.platforms.base.IMAGE_CACHE_DIR", tmp_path / "images")
    return tmp_path / "images"


def _age(path, days):
    old = time.time() - days * 86400
    os.utime(path, (old, old))


class TestHistoryImageCacheDir:
    def test_history_dir_is_a_subdir_of_the_image_cache(self, image_cache):
        assert get_history_image_cache_dir() == image_cache / HISTORY_IMAGE_SUBDIR
        assert get_history_image_cache_dir().is_dir()

    def test_an_explicit_home_resolves_that_profiles_cache(self, tmp_path):
        """One gateway serves many profiles: a named home wins over the active profile's cache."""
        home = tmp_path / "profiles" / "alice"
        assert get_history_image_cache_dir(home) == home / "cache" / "images" / HISTORY_IMAGE_SUBDIR

    def test_an_explicit_home_honors_a_populated_legacy_image_cache(self, tmp_path):
        home = tmp_path / "legacy"
        (home / "image_cache").mkdir(parents=True)
        (home / "image_cache" / "img_old.png").write_bytes(PNG_BYTES)
        assert get_history_image_cache_dir(home) == home / "image_cache" / HISTORY_IMAGE_SUBDIR

    def test_cache_history_image_writes_under_history(self, image_cache):
        path = cache_history_image_from_bytes(PNG_BYTES, ".png")
        assert path.startswith(str(image_cache / HISTORY_IMAGE_SUBDIR))
        assert Path(path).read_bytes() == PNG_BYTES

    def test_cache_history_image_writes_under_the_named_home(self, tmp_path, image_cache):
        home = tmp_path / "profiles" / "alice"
        path = Path(cache_history_image_from_bytes(PNG_BYTES, ".png", home=home))
        assert path.parent == home / "cache" / "images" / HISTORY_IMAGE_SUBDIR
        assert not (image_cache / HISTORY_IMAGE_SUBDIR).exists()

    def test_cache_history_image_rejects_non_image_bytes(self):
        """Same magic-byte guard as the inbound path: an HTML error page is not cached as a .png."""
        with pytest.raises(ValueError):
            cache_history_image_from_bytes(b"<html>error</html>", ".png")


class TestInboundSweepLeavesHistoryAlone:
    def test_24h_sweep_does_not_touch_history_images(self, image_cache):
        """The inbound-media sweep must not delete an image a live transcript still references."""
        history_path = cache_history_image_from_bytes(PNG_BYTES, ".png")
        _age(history_path, days=30)
        transient = get_image_cache_dir() / "img_transient.png"
        transient.write_bytes(PNG_BYTES)
        _age(transient, days=30)

        assert cleanup_image_cache(max_age_hours=24) == 1
        assert not transient.exists()
        assert Path(history_path).exists()

    def test_inbound_sweep_ignores_the_history_directory_itself(self, image_cache):
        get_history_image_cache_dir()
        assert cleanup_image_cache(max_age_hours=0) == 0


class TestHistoryImageSweep:
    def test_sweeps_files_past_the_session_retention_window(self, image_cache):
        old = cache_history_image_from_bytes(PNG_BYTES, ".png")
        fresh = cache_history_image_from_bytes(PNG_BYTES + b"\0", ".png")
        _age(old, days=100)

        assert cleanup_history_image_cache(90) == 1
        assert not Path(old).exists()
        assert Path(fresh).exists()

    @pytest.mark.parametrize("days", [0, -1])
    def test_non_positive_retention_keeps_everything(self, image_cache, days):
        ancient = cache_history_image_from_bytes(PNG_BYTES, ".png")
        _age(ancient, days=5000)
        assert cleanup_history_image_cache(days) == 0
        assert Path(ancient).exists()

    def test_sweep_is_scoped_to_the_named_home(self, tmp_path, image_cache):
        """The sweep of one profile never reaches another profile's (or the launch profile's) cache."""
        alice, bob = tmp_path / "profiles" / "alice", tmp_path / "profiles" / "bob"
        old_alice = cache_history_image_from_bytes(PNG_BYTES, ".png", home=alice)
        old_bob = cache_history_image_from_bytes(PNG_BYTES, ".png", home=bob)
        old_active = cache_history_image_from_bytes(PNG_BYTES, ".png")
        for path in (old_alice, old_bob, old_active):
            _age(path, days=100)

        assert cleanup_history_image_cache(90, home=alice) == 1
        assert not Path(old_alice).exists()
        assert Path(old_bob).exists() and Path(old_active).exists()

    def test_missing_cache_dir_is_a_noop(self, tmp_path):
        home = tmp_path / "never-used"
        assert cleanup_history_image_cache(90, home=home) == 0
        assert not home.exists()

    def test_only_cached_image_files_are_swept(self, image_cache):
        stray = get_history_image_cache_dir() / "notes.txt"
        stray.write_text("not ours")
        _age(stray, days=100)
        assert cleanup_history_image_cache(90) == 0
        assert stray.exists()


class TestContentAddressedNames:
    def test_same_bytes_reuse_one_file_and_refresh_its_age(self, image_cache):
        """A row flushed again (a compaction copy) names the same file; reuse restarts its retention clock."""
        first = cache_history_image_from_bytes(PNG_BYTES, ".png")
        _age(first, days=100)
        assert cache_history_image_from_bytes(PNG_BYTES, ".png") == first
        assert cleanup_history_image_cache(90) == 0
