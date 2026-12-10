"""Which profile owns a SQLite store when ``<root>/profiles`` is a symlink.

A host that keeps profiles elsewhere links ``~/.hermes/profiles`` to that directory. The store path
then resolves outside the root; the store must still name its profile, or every row it creates
carries no ``profile_name`` and the gateway treats the profile's sessions as foreign.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import hermes_constants
from persistence.sqlite.conversation._store.sessions import _own_profile_name


@pytest.mark.platforms("linux")
def test_a_store_behind_a_symlinked_profiles_dir_names_its_profile(tmp_path, monkeypatch):
    root = tmp_path / ".hermes"
    root.mkdir()
    real_profiles = tmp_path / "repo" / ".hermes" / "profiles"
    (real_profiles / "lab").mkdir(parents=True)
    (root / "profiles").symlink_to(real_profiles)
    monkeypatch.setattr(hermes_constants, "get_default_hermes_root", lambda: root)

    for home in (root / "profiles" / "lab", real_profiles / "lab"):
        assert _own_profile_name(SimpleNamespace(db_path=home / "state.db")) == "lab", home
    # A directory beside the linked one is still outside the profile tree.
    (tmp_path / "repo" / ".hermes" / "other" / "x").mkdir(parents=True)
    assert _own_profile_name(SimpleNamespace(db_path=tmp_path / "repo" / ".hermes" / "other" / "x" / "state.db")) is None
