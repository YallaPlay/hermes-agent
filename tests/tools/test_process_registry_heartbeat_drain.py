"""ProcessRegistry.drain_notifications drops stale and superseded heartbeat events."""

import time

import pytest

from terminal_backends.process_registry import ProcessRegistry, ProcessSession


@pytest.fixture()
def registry(monkeypatch):
    """A fresh ProcessRegistry. Fake sessions never reach the owner-death supervisor."""
    monkeypatch.setattr("hermes_cli.process_identity._update_supervised_pgids", lambda verb, pgids: None)
    return ProcessRegistry()


def _session(sid, *, exited=False):
    return ProcessSession(id=sid, command="long-job", task_id="t1", started_at=time.time(),
                          exited=exited, exit_code=0 if exited else None)


def _heartbeat_event(sid, seq):
    return {"type": "heartbeat", "session_id": sid, "seq": seq, "interval": 60,
            "elapsed": seq * 60, "command": "long-job", "output": f"beat {seq}\n"}


def test_drain_notifications_drops_heartbeats_of_an_exited_process(registry):
    """A heartbeat backlog requeued behind a long busy turn must not replay as
    "still running" turns after the process already exited."""
    registry._finished["proc_done"] = _session("proc_done", exited=True)
    for seq in (1, 2, 3):
        registry.completion_queue.put(_heartbeat_event("proc_done", seq))

    assert registry.drain_notifications() == []
    assert registry.completion_queue.empty()


def test_drain_notifications_keeps_only_newest_heartbeat_per_process(registry):
    registry._running["proc_live"] = _session("proc_live")
    registry._running["proc_other"] = _session("proc_other")
    for seq in (1, 2, 3):
        registry.completion_queue.put(_heartbeat_event("proc_live", seq))
    registry.completion_queue.put(_heartbeat_event("proc_other", 1))

    results = registry.drain_notifications()

    assert [(e["session_id"], e["seq"]) for e, _ in results] == [("proc_live", 3), ("proc_other", 1)]


def test_drain_notifications_keeps_completion_after_dropping_heartbeats(registry):
    """Only heartbeats are filtered: the exited process's completion still arrives."""
    registry._finished["proc_done"] = _session("proc_done", exited=True)
    registry.completion_queue.put(_heartbeat_event("proc_done", 1))
    registry.completion_queue.put({"type": "completion", "session_id": "proc_done",
                                   "command": "long-job", "exit_code": 0, "output": "done"})

    results = registry.drain_notifications(skip_poll_observed=False)

    assert [e["type"] for e, _ in results] == ["completion"]
