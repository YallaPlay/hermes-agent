"""The child system prompt carries a hard completion contract and an iteration-budget section.

A subagent has no user to hand back to; models otherwise end turns on "I'm now running the tests" /
"validation is underway" style updates after real tool work and report status=completed with no
deliverable. The budget section tells the child that one response's calls cost one iteration.
"""

from unittest.mock import MagicMock, patch

from agent.subagents.progress import _build_child_system_prompt


def test_completion_contract_precedes_summary_guidance():
    prompt = _build_child_system_prompt()
    assert "COMPLETION CONTRACT" in prompt
    assert "no user to hand back to" in prompt
    assert "not a final answer" in prompt
    assert prompt.index("COMPLETION CONTRACT") < prompt.index("Keep your final summary tight")
    assert "{contract}" not in prompt and "{budget}" not in prompt


def test_iteration_budget_with_explicit_max():
    prompt = _build_child_system_prompt(max_iterations=80)
    assert "Iteration Budget" in prompt
    assert "budget of 80 tool-calling iterations" in prompt
    assert "ONE iteration together" in prompt
    assert "execute_code" in prompt


def test_iteration_budget_without_max_stays_generic():
    prompt = _build_child_system_prompt()
    assert "Iteration Budget" in prompt
    assert "limited budget of tool-calling iterations" in prompt
    assert "budget of None" not in prompt


def test_orchestrator_prompt_keeps_contract_and_role_block():
    prompt = _build_child_system_prompt(role="orchestrator", max_spawn_depth=3, child_depth=1, max_iterations=50)
    assert "COMPLETION CONTRACT" in prompt and "budget of 50" in prompt
    assert "Subagent Spawning (Orchestrator Role)" in prompt


def test_built_child_prompt_states_the_configured_budget():
    from agent.subagents import spawn

    captured = {}

    def fake_prompt(**kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after prompt")

    with patch.object(spawn, "_build_child_system_prompt", fake_prompt), \
            patch.object(spawn, "_resolve_workspace_hint", return_value=None):
        try:
            spawn._build_child_agent(
                task_index=0, goal="g", context=None, toolsets=None, model=None, max_iterations=77,
                task_count=1, parent_agent=MagicMock(_delegate_depth=0),
            )
        except RuntimeError:
            pass
    assert captured.get("max_iterations") == 77
