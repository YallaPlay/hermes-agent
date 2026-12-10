"""Gateway session/list pages on fork/subagent family boundaries."""
import asyncio

from acp_adapter.catalog import group_session_families
from acp_adapter.gateway_server import GatewayACPAgent
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def _row(sid, parent=None):
    return {"session_id": sid, "parent_id": parent}


def test_families_group_descendants_under_their_listed_root():
    rows = [_row("fork-b", "a"), _row("b"), _row("a"), _row("child", "fork-b"), _row("orphan", "gone"),
            _row("loop-1", "loop-2"), _row("loop-2", "loop-1")]
    families = [[row["session_id"] for row in fam] for fam in group_session_families(rows)]
    # Families order by their freshest member; an unlisted parent leaves its child a root;
    # a lineage cycle still terminates.
    assert families[:3] == [["fork-b", "a", "child"], ["b"], ["orphan"]]
    assert sorted(sid for fam in families[3:] for sid in fam) == ["loop-1", "loop-2"]


def test_gateway_list_pages_never_split_a_family(tmp_path):
    """55 roots: the oldest has a fork that is the newest row of all. A row cut would put the
    fork on page one and its parent on page two."""
    cwd = str(tmp_path)
    with open_persistence(profile_scope(home=tmp_path)) as db:
        for i in range(55):
            seed_session(db, f"root-{i:02d}", "acp", cwd=cwd)
            seed_messages(db, f"root-{i:02d}", {"role": "user", "content": f"turn {i}"})
        seed_session(db, "late-fork", "acp", cwd=cwd, model_config={"_forked_from": "root-00"})
        seed_messages(db, "late-fork", {"role": "user", "content": "fork turn"})
        # root-00 is the oldest, late-fork the newest.
        for i in range(55):
            db.sessions.touch_activity(f"root-{i:02d}", 1_000_000 + i)
        db.sessions.touch_activity("late-fork", 2_000_000)
    agent = GatewayACPAgent.__new__(GatewayACPAgent)
    agent._home = tmp_path
    first = asyncio.run(agent.list_sessions(cwd=cwd))
    ids = [s.session_id for s in first.sessions]
    assert ids[:2] == ["late-fork", "root-00"]
    # 50 families, 51 rows: the fork rides with its parent and does not take a family slot.
    assert len(ids) == 51 and first.next_cursor == ids[-1]
    second = asyncio.run(agent.list_sessions(cwd=cwd, cursor=first.next_cursor))
    assert len(second.sessions) == 5 and second.next_cursor is None
    assert not {s.session_id for s in second.sessions} & set(ids)
    # A cursor inside a family resumes after the whole family.
    resumed = asyncio.run(agent.list_sessions(cwd=cwd, cursor="late-fork"))
    assert resumed.sessions[0].session_id == ids[2]
