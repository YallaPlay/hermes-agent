"""Cumulative message snapshots in a Responses stream collapse to the longest one.

Some Responses-compatible providers (Bedrock Mantle) emit each answer as growing
``response.output_item.done`` message items (``Hello``, then ``Hello world``). Kept side by
side, the normalizer joins them and the turn repeats its own text.
"""

from types import SimpleNamespace

from agent.codex_runtime import _consume_codex_event_stream


def _event(event_type: str, **fields) -> SimpleNamespace:
    return SimpleNamespace(type=event_type, **fields)


def _message(text: str, **fields) -> SimpleNamespace:
    return SimpleNamespace(type="message", role="assistant", status="completed",
                           content=[SimpleNamespace(type="output_text", text=text)], **fields)


def _done(item) -> SimpleNamespace:
    return _event("response.output_item.done", item=item)


_COMPLETED = _event("response.completed", response=SimpleNamespace(status="completed", usage=None, id="r1"))


def _texts(result) -> list:
    return [item.content[0].text if item.type == "message" else item.type for item in result.output]


def test_a_single_message_passes_through():
    result = _consume_codex_event_stream(iter([_done(_message("hello")), _COMPLETED]), model="test")
    assert _texts(result) == ["hello"]


def test_cumulative_snapshots_keep_only_the_longest():
    events = [_done(_message("ab")), _done(_message("abcd")), _done(_message("abcdef")), _COMPLETED]
    assert _texts(_consume_codex_event_stream(iter(events), model="test")) == ["abcdef"]


def test_output_text_follows_the_surviving_snapshot_not_every_delta():
    events = [
        _event("response.output_text.delta", delta="Hello"), _done(_message("Hello")),
        _event("response.output_text.delta", delta="Hello world"), _done(_message("Hello world")),
        _COMPLETED,
    ]
    result = _consume_codex_event_stream(iter(events), model="test")
    assert _texts(result) == ["Hello world"]
    assert result.output_text == "Hello world"


def test_a_tool_call_after_the_snapshots_is_kept():
    call = SimpleNamespace(type="function_call", name="tool", arguments="{}", call_id="c1", id="fc1")
    events = [_done(_message("part1")), _done(_message("part1part2")), _done(call), _COMPLETED]
    assert _texts(_consume_codex_event_stream(iter(events), model="test")) == ["part1part2", "function_call"]


def test_a_message_after_a_tool_call_starts_a_new_slot():
    call = SimpleNamespace(type="function_call", name="tool", arguments="{}", call_id="c1", id="fc1")
    events = [_done(_message("before")), _done(call), _done(_message("before and after")), _COMPLETED]
    assert _texts(_consume_codex_event_stream(iter(events), model="test")) == [
        "before", "function_call", "before and after"]


def test_distinct_adjacent_messages_are_both_kept():
    events = [_done(_message("First answer.")), _done(_message("Second answer.")), _COMPLETED]
    result = _consume_codex_event_stream(iter(events), model="test")
    assert _texts(result) == ["First answer.", "Second answer."]
    assert result.output_text == ""  # no deltas streamed, nothing collapsed: unchanged behavior


def test_commentary_never_collapses_into_the_answer():
    events = [_done(_message("Checking", phase="commentary")), _done(_message("Checking the file")), _COMPLETED]
    assert _texts(_consume_codex_event_stream(iter(events), model="test")) == ["Checking", "Checking the file"]


def test_text_deltas_without_done_items_still_synthesize_one_message():
    events = [_event("response.output_text.delta", delta="hello "),
              _event("response.output_text.delta", delta="world"), _COMPLETED]
    result = _consume_codex_event_stream(iter(events), model="test")
    assert result.output_text == "hello world"
    assert _texts(result) == ["hello world"]
