"""Tests for live session context breakdown."""

from unittest.mock import MagicMock, patch

from agent.context_breakdown import compute_session_context_breakdown

def _make_agent(
    *,
    stable: str = "identity and guidance",
    context: str = "",
    volatile: str = "timestamp line",
    tools: list | None = None,
    context_length: int = 200_000,
    last_prompt_tokens: int = 0,
):
    agent = MagicMock()
    agent.model = "openai/gpt-5.4"
    agent.tools = tools or [
        {"type": "function", "function": {"name": "terminal", "description": "run"}},
        {"type": "function", "function": {"name": "mcp_demo_tool", "description": "mcp"}},
        {"type": "function", "function": {"name": "delegate_task", "description": "spawn"}},
    ]
    agent._memory_store = None
    agent._memory_enabled = True
    agent._user_profile_enabled = True
    agent.context_compressor = MagicMock(
        context_length=context_length,
        last_prompt_tokens=last_prompt_tokens,
    )
    return agent, {"stable": stable, "context": context, "volatile": volatile}

def test_breakdown_includes_major_categories():
    stable = (
        "base guidance\n"
        "<available_skills>\n  demo:\n    - hello: hi\n</available_skills>"
    )
    context = "# Project Context\nFollow AGENTS.md"
    volatile = "Current time: now"
    history = [{"role": "user", "content": "hello there"}]
    agent, parts = _make_agent(stable=stable, context=context, volatile=volatile)

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, history)

    ids = {item["id"] for item in data["categories"]}
    assert {"system_prompt", "tool_definitions", "rules", "skills", "mcp", "subagent_definitions", "conversation"} <= ids
    assert data["context_max"] == 200_000
    assert data["estimated_total"] > 0

def test_context_used_never_exceeds_model_window():
    """Regression for #109760: anchor + appended-delta estimate can overshoot the window
    (355.8k / 262.1k); one prompt can never be larger than the model's context."""
    from agent.context_breakdown import context_usage_fields
    from agent.usage_anchor import capture_usage_anchor

    history = [{"role": "user", "content": "start"}, {"role": "assistant", "content": "ok"}]
    agent, parts = _make_agent(context_length=262_144)
    agent._turn_base_usage_anchor = capture_usage_anchor(250_000, 1_000, history)
    history = history + [{"role": "user", "content": "x" * 800_000}]

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, history)

    assert data["context_source"] == "provider_usage_plus_estimate"
    assert data["context_used"] <= data["context_max"]
    assert data["context_percent"] == 100

    seeded = context_usage_fields(MagicMock(context_length=262_144, last_prompt_tokens=400_000,
                                            last_real_prompt_tokens=150_000))
    assert seeded["context_used"] <= seeded["context_max"]

def test_context_usage_falls_back_to_compression_estimate_until_real_usage():
    """After a compaction the provider reading is reset to -1; the meter shows the compressed
    estimate until the next real usage arrives instead of going blank."""
    from agent.context_breakdown import context_usage_fields

    compressor = MagicMock(context_length=200_000, last_prompt_tokens=-1, last_real_prompt_tokens=150_000,
                           awaiting_real_usage_after_compression=True, last_compression_rough_tokens=40_000)
    fields = context_usage_fields(compressor)
    assert fields["context_used"] == 40_000
    assert fields["context_percent"] == 20
    assert fields["context_source"] == "local_estimate"
    assert fields["context_estimated"] is True

    compressor.awaiting_real_usage_after_compression = False
    assert context_usage_fields(compressor) == {}

def test_empty_transcript_still_reports_the_conversation_category():
    """Zero conversation tokens is a measurement, not an absence (#87903).

    A fresh session (or one whose first turn never completed) estimates the
    conversation at zero. Dropping the row there made "the transcript is empty"
    render identically to "the breakdown never measured it" — the Desktop
    Context usage panel hid Conversation until a turn completed. Structurally
    absent categories (mcp/memory/skills with nothing configured) stay dropped.
    """
    agent, parts = _make_agent(
        tools=[{"type": "function", "function": {"name": "terminal", "description": "run"}}]
    )
    history = []  # nothing said yet

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, history)

    categories = {item["id"]: item["tokens"] for item in data["categories"]}
    assert categories["conversation"] == 0
    # Optional surfaces with nothing configured are still omitted at zero —
    # "not configured" is exactly what their absence communicates.
    assert "mcp" not in categories
    assert "skills" not in categories

# ── /context renderers (pure functions over the payload) ────────────────────

from agent.context_breakdown import (
    render_context_breakdown_lines,
    render_context_grid,
)

def _payload(**overrides):
    base = {
        "categories": [
            {"id": "system_prompt", "label": "System prompt", "tokens": 10_000},
            {"id": "tool_definitions", "label": "Tool definitions", "tokens": 20_000},
            {"id": "skills", "label": "Skills", "tokens": 5_000},
            {"id": "conversation", "label": "Conversation", "tokens": 15_000},
        ],
        "context_max": 200_000,
        "context_percent": 25,
        "context_used": 50_000,
        "estimated_total": 50_000,
        "model": "openai/gpt-test",
    }
    base.update(overrides)
    return base

def test_grid_is_5x20_and_mostly_free():
    rows = render_context_grid(_payload())
    assert len(rows) == 5
    cells = " ".join(rows).split(" ")
    assert len(cells) == 100
    # 50k / 200k → 25 used cells, 75 free
    assert cells.count("·") == 75
    # Category glyphs proportional: 10k→5, 20k→10, 5k→2-3, 15k→7-8 cells
    assert cells.count("■") == 5
    assert cells.count("▣") == 10

def test_breakdown_lines_grid_toggle():
    with_grid = render_context_breakdown_lines(_payload(), grid=True)
    without = render_context_breakdown_lines(_payload(), grid=False)
    assert any("·" in line for line in with_grid[:5])
    assert not any("·" in line for line in without[:2])


def test_breakdown_categories_carry_detail_rows():
    context = (
        "# Project Context\n\nThe following project context files have been loaded"
        " and should be followed:\n\n## .hermes.md\n\nrepo rules here\n\n## AGENTS.md\n\nagent rules"
    )
    stable = "base guidance\n<available_skills>\n  demo:\n    - hello: hi\n    - other: desc\n</available_skills>"
    history = [
        {"role": "user", "content": "hello there"},
        {"role": "assistant", "content": "hi"},
        {"role": "tool", "content": "output"},
    ]
    agent, parts = _make_agent(stable=stable, context=context)

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, history)

    by_id = {item["id"]: item for item in data["categories"]}
    assert [row["label"] for row in by_id["rules"]["detail"]] == [".hermes.md", "AGENTS.md"]
    assert {row["label"] for row in by_id["tool_definitions"]["detail"]} == {"terminal"}
    assert [row["label"] for row in by_id["mcp"]["detail"]] == ["mcp_demo_tool"]
    assert [row["label"] for row in by_id["conversation"]["detail"]] == [
        "1 user message", "1 assistant message", "1 tool message"]
    assert by_id["skills"]["detail"] == [{"label": "2 skills indexed", "tokens": None}]
    assert by_id["system_prompt"]["detail"] == []


def test_breakdown_memory_detail_splits_memory_and_user_profile():
    agent, parts = _make_agent()
    agent._memory_store = MagicMock(format_for_system_prompt=lambda kind: f"<{kind} block with some text>")
    parts["volatile"] = "now\n<memory block with some text>\n<user block with some text>"

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, [])

    memory = next(item for item in data["categories"] if item["id"] == "memory")
    assert [row["label"] for row in memory["detail"]] == ["Agent memory", "User profile"]


def _injected_breakdown(content):
    from agent.memory_context import build_memory_context_block
    from agent.turn_context import compose_multimodal_context_part, compose_user_api_content

    agent, parts = _make_agent()
    agent._turn_base_usage_anchor = agent._usage_anchor = None
    agent._last_ext_prefetch_cache = "## Mnemosyne Context\n" + "recalled fact. " * 400
    agent._last_plugin_user_context = "plugin context " * 100
    turn = {"role": "user", "content": content}
    if isinstance(content, str):
        turn["api_content"] = compose_user_api_content(content, agent._last_ext_prefetch_cache,
                                                       agent._last_plugin_user_context)
    else:
        content.append({"type": "text", "text": compose_multimodal_context_part(
            agent._last_ext_prefetch_cache, agent._last_plugin_user_context)})
    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, [turn])
    return data, build_memory_context_block(agent._last_ext_prefetch_cache), agent._last_plugin_user_context


def test_breakdown_counts_the_turn_injections_as_memory_once():
    """Mnemosyne's prefetch and pre_llm_call context ride the current user message; the Memory category counts
    them and the conversation category no longer does."""
    from agent.context_breakdown import _chars_to_tokens

    for content in ("hello", [{"type": "text", "text": "hello"}]):
        data, fenced, plugin_ctx = _injected_breakdown(content)
        by_id = {item["id"]: item for item in data["categories"]}
        assert [row["label"] for row in by_id["memory"]["detail"]] == [
            "Memory provider prefetch (injected this turn)", "Plugin context (injected this turn)"]
        assert by_id["memory"]["detail"][0]["tokens"] == _chars_to_tokens(fenced)
        assert by_id["memory"]["tokens"] >= _chars_to_tokens(fenced) + _chars_to_tokens(plugin_ctx)
        assert by_id["conversation"]["tokens"] < 100
        assert data["estimated_total"] == sum(item["tokens"] for item in data["categories"])


def test_stored_breakdown_carries_the_same_detail_rows():
    from agent.context_breakdown import stored_context_breakdown
    prompt = "identity\n<available_skills>\n  demo:\n    - hello: hi\n</available_skills>"
    tools = [{"type": "function", "function": {"name": "terminal", "description": "run"}}]
    data = stored_context_breakdown(prompt, tools, [{"role": "user", "content": "hi"}])
    by_id = {item["id"]: item for item in data["categories"]}
    assert by_id["skills"]["detail"] == [{"label": "1 skills indexed", "tokens": None}]
    assert [row["label"] for row in by_id["tool_definitions"]["detail"]] == ["terminal"]
    assert [row["label"] for row in by_id["conversation"]["detail"]] == ["1 user message"]


def test_breakdown_reports_session_cache_stats():
    agent, parts = _make_agent()
    agent.session_input_tokens = 1_000
    agent.session_cache_read_tokens = 8_500
    agent.session_cache_write_tokens = 500
    agent.session_api_calls = 7

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, [])

    assert data["cache"] == {"read_tokens": 8_500, "write_tokens": 500, "uncached_input_tokens": 1_000,
                             "hit_percent": 85.0, "api_calls": 7}


def test_breakdown_cache_stats_none_without_traffic():
    agent, parts = _make_agent()
    agent.session_input_tokens = agent.session_cache_read_tokens = 0
    agent.session_cache_write_tokens = agent.session_api_calls = 0

    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, [])

    assert data["cache"] is None


def test_live_breakdown_validates_against_the_wire_contract():
    from tui_gateway.contracts.sessions import SessionContextBreakdownResult
    agent, parts = _make_agent(context="# Project Context\n\n## AGENTS.md\n\nrules",
                               stable="x\n<available_skills>\n    - hello: hi\n</available_skills>")
    agent.session_input_tokens, agent.session_cache_read_tokens = 100, 300
    agent.session_cache_write_tokens, agent.session_api_calls = 0, 2
    agent.persistence = None
    agent.context_compressor.compression_count = 1
    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        data = compute_session_context_breakdown(agent, [{"role": "user", "content": "hi"}])
    data["context_files"] = []
    result = SessionContextBreakdownResult.model_validate(data)
    assert result.cache.hit_percent == 75.0 and result.compaction.count == 1
    assert any(category.detail for category in result.categories)
