"""The ``compaction`` field of the live context breakdown: boundaries read from the stored rows through the
v1 storage interface (``include_compacted`` view) and the active compression-failure cooldown."""

import time
from unittest.mock import MagicMock, patch

import pytest

from agent.context_breakdown import compute_session_context_breakdown
from agent.context_compressor import SUMMARY_PREFIX
from persistence.conversation.messages import NewMessage
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


@pytest.fixture
def store(tmp_path):
    with open_persistence(profile_scope(home=tmp_path)) as persistence:
        seed_session(persistence, "sess-1", "acp")
        yield persistence


def _agent(persistence, *, compression_count=0, session_id="sess-1"):
    agent = MagicMock()
    agent.model = "openai/gpt-5.4"
    agent.tools = [{"type": "function", "function": {"name": "terminal", "description": "run"}}]
    agent._memory_store = None
    agent.session_id = session_id
    agent.persistence = persistence
    agent.session_input_tokens = agent.session_cache_read_tokens = agent.session_cache_write_tokens = 0
    agent.context_compressor = MagicMock(context_length=200_000, last_prompt_tokens=0,
                                         compression_count=compression_count)
    return agent


def _breakdown(agent):
    parts = {"stable": "identity", "context": "", "volatile": "now"}
    with patch("agent.system_prompt.build_system_prompt_parts", return_value=parts):
        return compute_session_context_breakdown(agent, [])


def _compact(store, *messages):
    store.messages.compact("sess-1", [NewMessage.from_live(m) for m in messages])


def _summary(n, ts):
    return {"role": "user", "content": f"{SUMMARY_PREFIX}\nsummary body number {n}", "_compressed_summary": True,
            "timestamp": ts}


def test_compaction_none_without_history_or_failure(store):
    assert _breakdown(_agent(store))["compaction"] is None


def test_compaction_events_derived_from_stored_boundaries(store):
    seed_messages(store, "sess-1", {"role": "user", "content": "turn one"}, {"role": "assistant", "content": "reply one"})
    first, second = time.time() - 120, time.time() - 30
    _compact(store, _summary(1, first), {"role": "user", "content": "turn two", "timestamp": first},
             {"role": "assistant", "content": "reply two", "timestamp": first})
    _compact(store, _summary(2, second), {"role": "user", "content": "turn three", "timestamp": second})

    compaction = _breakdown(_agent(store, compression_count=0))["compaction"]

    assert compaction["count"] == 2
    one, two = compaction["events"]
    # Boundary 1 summarized the two seeded turns; boundary 2 the first compacted set minus its own summary.
    assert one["messages_before"] == 2 and two["messages_before"] == 2
    assert one["summary_tokens"] > 0 and abs(one["timestamp"] - first) < 1
    assert "failure" not in compaction


def test_carried_forward_summary_is_one_compaction(store):
    ts = time.time() - 60
    _compact(store, _summary(1, ts), {"role": "user", "content": "turn", "timestamp": ts})
    _compact(store, _summary(1, ts + 30), {"role": "user", "content": "turn", "timestamp": ts + 30})
    assert _breakdown(_agent(store))["compaction"]["count"] == 1


def test_rewound_rows_are_not_history(store):
    seed_messages(store, "sess-1", {"role": "user", "content": "turn one"})
    ts = time.time() - 60
    _compact(store, _summary(1, ts), {"role": "user", "content": "turn", "timestamp": ts})
    from persistence.conversation.messages import ReplaceMode
    store.messages.replace_transcript("sess-1", [NewMessage.from_live({"role": "user", "content": "fresh"})],
                                      mode=ReplaceMode.ARCHIVE_DROPPED)
    from persistence.conversation.messages import TranscriptRead, TranscriptView
    from persistence.core.conventions import RowVisibility
    rows = store.messages.read_transcript("sess-1", TranscriptRead(view=TranscriptView.ALL))
    assert any(row.compressed_summary and row.visibility is RowVisibility.REWOUND for row in rows)
    # The only boundary was rewound away: no compaction left to report.
    assert _breakdown(_agent(store))["compaction"] is None


def test_compaction_count_prefers_live_compressor_counter(store):
    compaction = _breakdown(_agent(store, compression_count=3))["compaction"]
    assert compaction == {"count": 3, "events": []}


def test_compaction_failure_cooldown_surfaces(store):
    store.messages.record_compression_cooldown("sess-1", time.time() + 300, "aux model exploded")

    compaction = _breakdown(_agent(store))["compaction"]

    assert compaction["count"] == 0
    assert compaction["failure"]["error"] == "aux model exploded"
    assert 0 < compaction["failure"]["remaining_seconds"] <= 300


def test_compaction_none_without_persistence():
    assert _breakdown(_agent(None))["compaction"] is None


def test_compaction_ignores_non_summary_mentions(store):
    seed_messages(store, "sess-1", {"role": "user",
                                    "content": "docs say [END OF PRIOR CONTEXT — COMPACTION SUMMARY BELOW] is a marker"})
    assert _breakdown(_agent(store))["compaction"] is None


def test_unreadable_store_degrades_to_the_live_counter():
    broken = MagicMock()
    broken.messages.read_transcript.side_effect = RuntimeError("disk gone")
    broken.messages.read_compression_cooldown.side_effect = RuntimeError("disk gone")
    assert _breakdown(_agent(broken, compression_count=1))["compaction"] == {"count": 1, "events": []}
