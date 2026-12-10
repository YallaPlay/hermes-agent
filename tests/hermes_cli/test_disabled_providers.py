"""Tests for the config-driven ``disabled_providers`` filter.

Providers listed under ``disabled_providers`` in config.yaml must disappear
from ``list_available_providers`` (and therefore from every picker surface
built on it), even when ambient system credentials would authenticate them
— e.g. copilot piggybacking on a logged-in ``gh`` CLI.
"""

import json
from unittest.mock import patch

import pytest

from hermes_cli import models


def _provider_ids():
    return {p["id"] for p in models.list_available_providers()}


@pytest.fixture(autouse=True)
def provider_alias(monkeypatch):
    # v0.23 moved Copilot and its aliases to the optional github-copilot plugin.
    # Exercise the hide-list contract without requiring that plugin to be installed.
    monkeypatch.setattr(models, "_PROVIDER_ALIASES", {"sample-alias": "sample"})


class TestDisabledProviders:
    @pytest.fixture(autouse=True)
    def provider_catalog(self, monkeypatch):
        from hermes_cli.models_catalog_static import ProviderEntry

        monkeypatch.setattr(models, "CANONICAL_PROVIDERS", [
            ProviderEntry("sample", "Sample", "Test provider"),
            ProviderEntry("kept", "Kept", "Other test provider"),
        ])

    def test_no_config_key_keeps_all_providers(self):
        with patch("hermes_cli.config.load_config_readonly", return_value={}):
            ids = _provider_ids()
        assert "sample" in ids
        assert "custom" in ids

    def test_disabled_provider_is_omitted(self):
        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"disabled_providers": ["sample"]},
        ):
            ids = _provider_ids()
        assert "sample" not in ids
        assert "kept" in ids

    def test_string_value_and_aliases_normalize(self):
        # A bare string (not a list) and a provider alias both work.
        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"disabled_providers": "sample-alias"},
        ):
            ids = _provider_ids()
        assert "sample" not in ids

    def test_custom_can_be_disabled(self):
        with patch(
            "hermes_cli.config.load_config_readonly",
            return_value={"disabled_providers": ["custom"]},
        ):
            ids = _provider_ids()
        assert "custom" not in ids

    def test_config_error_fails_open(self):
        with patch("hermes_cli.config.load_config_readonly", side_effect=RuntimeError("boom")):
            ids = _provider_ids()
        assert "sample" in ids


@pytest.mark.parametrize("listing", ["list_authenticated_providers", "list_picker_providers"])
@pytest.mark.parametrize("disabled,expected_hidden", [
    (["hidden"], "hidden"), ("hidden", "hidden"), (["custom"], "custom"),
    ("sample-alias", "sample"),
])
def test_disabled_config_reaches_new_picker(listing, disabled, expected_hidden, monkeypatch, tmp_path):
    """Exercise actual row assembly through the v0.22.2 path and real config loader."""
    from hermes_cli import model_switch_providers

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    cfg = {
        "model": {"provider": "custom", "base_url": "http://bare.invalid/v1", "default": "bare-model"},
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(cfg))
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.auth.PROVIDER_REGISTRY", {})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    monkeypatch.setattr("hermes_cli.models.CANONICAL_PROVIDERS", [])
    monkeypatch.setattr(model_switch_providers, "_build_curated_lists", lambda *a, **kw: {})
    monkeypatch.setattr(model_switch_providers, "_discover_endpoint_models", lambda *a, **kw: (None, False))
    providers = {
        name: {"api": f"http://{name}.invalid/v1", "models": ["test-model"], "discover_models": False}
        for name in ("hidden", "kept", "excluded", "sample")
    }
    list_providers = getattr(model_switch_providers, listing)
    kwargs = dict(user_providers=providers, excluded_providers=["excluded"], probe_custom_providers=False)
    before = {row["slug"] for row in list_providers(**kwargs)}
    assert {"hidden", "kept", "custom", "sample"} <= before
    assert "excluded" not in before

    cfg["disabled_providers"] = disabled
    config_path.write_text(json.dumps(cfg))
    after = {row["slug"] for row in list_providers(**kwargs)}
    assert after == before - {expected_hidden}


# The shape every profile ships (a YAML block list), read through the real loader.
_PROFILE_YAML = "model:\n  provider: kept\n  default: kept-model\ndisabled_providers:\n  - copilot\n"


@pytest.mark.parametrize("surface", ["available", "authenticated", "acp_picker"])
def test_profile_yaml_shape_hides_copilot_everywhere(surface, monkeypatch, tmp_path):
    """``disabled_providers: [copilot]`` hides Copilot from ``hermes model``, ``/model`` and the ACP
    picker (``build_model_state`` -> ``build_models_payload`` -> ``list_authenticated_providers``)."""
    from hermes_cli import model_switch_providers
    from hermes_cli.models_catalog_static import ProviderEntry

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text(_PROFILE_YAML)
    monkeypatch.setattr(models, "CANONICAL_PROVIDERS", [
        ProviderEntry("copilot", "GitHub Copilot", "test"), ProviderEntry("kept", "Kept", "test")])
    monkeypatch.setattr("agent.models_dev.fetch_models_dev", dict)
    monkeypatch.setattr("hermes_cli.auth.PROVIDER_REGISTRY", {})
    monkeypatch.setattr("hermes_cli.providers.HERMES_OVERLAYS", {})
    monkeypatch.setattr(model_switch_providers, "_build_curated_lists", lambda *a, **kw: {})
    monkeypatch.setattr(model_switch_providers, "_discover_endpoint_models", lambda *a, **kw: (None, False))
    # Ambient credentials (a logged-in ``gh``) make Copilot look configured.
    providers = {name: {"api": f"http://{name}.invalid/v1", "models": ["m"], "discover_models": False}
                 for name in ("copilot", "kept")}

    if surface == "available":
        ids = _provider_ids()
    elif surface == "authenticated":
        ids = {row["slug"] for row in model_switch_providers.list_authenticated_providers(
            user_providers=providers, probe_custom_providers=False)}
    else:
        from acp_adapter.model_catalog import build_model_state
        from hermes_cli.inventory import ConfigContext
        ctx = ConfigContext(current_provider="kept", current_model="kept-model", current_base_url="",
                            user_providers=providers, custom_providers=[])
        monkeypatch.setattr("hermes_cli.inventory.load_picker_context", lambda: ctx)
        monkeypatch.setattr("acp_adapter.model_catalog._named_custom_provider_catalogs", list)
        state = build_model_state("kept-model", "kept", "")
        ids = {item.model_id.split(":", 1)[0] for item in state.available_models}
    assert "kept" in ids
    assert "copilot" not in ids
