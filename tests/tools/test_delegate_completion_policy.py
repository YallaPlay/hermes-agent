"""delegate_task completion_policy: required results join the current tool call by default; only an explicit
'deferred' runs a top-level model call in the background, and an orchestrator child always waits."""

from unittest.mock import MagicMock, patch

import pytest

from tools.delegate_task_tool import (
    DELEGATE_TASK_SCHEMA,
    _build_dynamic_schema_overrides,
    _model_background_value,
)


def _parent(depth: int = 0) -> MagicMock:
    parent = MagicMock()
    parent._delegate_depth = depth
    return parent


def test_completion_policy_schema():
    props = DELEGATE_TASK_SCHEMA["parameters"]["properties"]
    assert props["completion_policy"]["enum"] == ["required", "deferred"]
    assert props["completion_policy"]["default"] == "required"
    assert "background" not in props


def test_description_matches_required_policy():
    description = _build_dynamic_schema_overrides()["description"]
    assert "Required results return in this tool call by default" in description
    assert "completion_policy='deferred'" in description
    assert "list/steer/stop" in description


def test_registry_fallback_uses_the_same_completion_policy():
    assert _model_background_value({}, _parent(0)) is False
    assert _model_background_value({"completion_policy": "deferred"}, _parent(0)) is True
    assert _model_background_value({"completion_policy": "deferred"}, _parent(1)) is False


def _dispatched_background(depth: int, args: dict) -> bool:
    import run_agent

    captured = {}

    def fake_delegate_task(**kwargs):
        captured.update(kwargs)
        return "{}"

    with patch("agent.subagents.spawn.delegate_task", fake_delegate_task):
        run_agent.AIAgent._dispatch_delegate_task(_parent(depth), args)
    return captured["background"]


@pytest.mark.parametrize(("depth", "args", "expected"), [
    (0, {"goal": "test"}, False),
    (0, {"goal": "test", "completion_policy": "required"}, False),
    (0, {"goal": "test", "completion_policy": "deferred"}, True),
    (0, {"goal": "test", "completion_policy": "unexpected"}, False),
    (0, {"goal": "test", "background": True}, False),
    (1, {"goal": "test", "completion_policy": "deferred"}, False),
], ids=["default-required", "required", "deferred", "unknown-fails-closed", "legacy-background-ignored",
        "orchestrator-waits"])
def test_model_dispatch_background_follows_completion_policy(depth, args, expected):
    assert _dispatched_background(depth, args) is expected
