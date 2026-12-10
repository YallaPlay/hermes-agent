"""Gateway session/list nests delegate children and forks under their listed parent."""
import asyncio
import time

from acp_adapter.catalog import catalog_sessions
from acp_adapter.gateway_server import GatewayACPAgent
from persistence_assembly import open_persistence, profile_scope
from tests.fixtures.storage_seed import seed_messages, seed_session


def _store(home):
    return open_persistence(profile_scope(home=home))


def _seed(home):
    cwd = str(home)
    with _store(home) as db:
        seed_session(db, 'parent', 'acp', cwd=cwd)
        seed_messages(db, 'parent', {'role': 'user', 'content': 'parent turn'})
        seed_session(db, 'child', 'subagent', cwd='/elsewhere', parent_session_id='parent',
                     model_config={'_delegate_from': 'parent'})
        seed_messages(db, 'child', {'role': 'user', 'content': 'delegated goal'})
        seed_session(db, 'slack', 'acp', cwd=cwd)
        seed_messages(db, 'slack', {'role': 'user', 'content': '[Slack runtime context] teammate DM'},
                      {'role': 'assistant', 'content': 'reply'})
        seed_session(db, 'fork', 'acp', cwd=cwd, model_config={'_forked_from': 'slack'})
        seed_messages(db, 'fork', {'role': 'user', 'content': '[Slack runtime context] copied envelope'})
        seed_session(db, 'branch', 'acp', cwd=cwd, model_config={'_branched_from': 'parent'})
        seed_messages(db, 'branch', {'role': 'user', 'content': 'branched turn'})
        seed_session(db, 'cli-parent', 'cli', cwd=cwd)
        seed_messages(db, 'cli-parent', {'role': 'user', 'content': 'cli turn'})
        seed_session(db, 'cli-child', 'subagent', cwd=cwd, parent_session_id='cli-parent',
                     model_config={'_delegate_from': 'cli-parent'})
        seed_messages(db, 'cli-child', {'role': 'user', 'content': 'cli delegation'})


class _Editor:
    def __init__(self):
        self.updates = []

    async def session_update(self, session_id, update, **kwargs):
        self.updates.append((session_id, update))


async def _no_gateway():
    raise AssertionError('a delegate child must not reach the owner')


def _gateway(home, *, editor=False):
    agent = GatewayACPAgent.__new__(GatewayACPAgent)
    agent._home = home
    if editor:
        agent._conn, agent._client = _Editor(), _no_gateway
    return agent


def _listed_meta(agent, cwd, **kwargs):
    resp = asyncio.run(agent.list_sessions(cwd=cwd, **kwargs))
    return {s.session_id: (s.field_meta or {}).get('hermes', {}) for s in resp.sessions}


def test_catalog_lists_delegate_children_and_fork_lineage(tmp_path):
    _seed(tmp_path)
    rows = {row['session_id']: row for row in catalog_sessions(tmp_path, str(tmp_path))}
    # A child of an unlisted parent (a CLI chat) stays out; a listed parent's child is in,
    # whatever its own cwd.
    assert set(rows) == {'parent', 'child', 'slack', 'fork', 'branch'}
    assert rows['child']['subagent'] is True and rows['child']['parent_id'] == 'parent'
    assert rows['fork']['parent_id'] == 'slack' and rows['branch']['parent_id'] == 'parent'
    assert rows['parent']['parent_id'] is None


def test_gateway_list_sessions_stamps_lineage_meta(tmp_path):
    _seed(tmp_path)
    meta = _listed_meta(_gateway(tmp_path), str(tmp_path))
    assert meta['child'] == {'forkedFrom': 'parent', 'isSubagent': True, 'messageCount': 1}
    assert meta['fork'] == {'forkedFrom': 'slack', 'messageCount': 1}
    assert meta['branch'] == {'forkedFrom': 'parent', 'messageCount': 1}
    assert meta['parent'] == {'messageCount': 1}


def test_gateway_list_sessions_reports_slack_and_message_count(tmp_path):
    """A Slack-bot original carries the badge (a fork of it copies the envelope, not the badge),
    and every row carries the stored count the client re-replays an open tab on. The dropped
    in-process fields (owner, activity) stay off the wire."""
    _seed(tmp_path)
    with _store(tmp_path) as db:
        db.sessions.touch_activity('slack', description='tool running: terminal')
    meta = _listed_meta(_gateway(tmp_path), str(tmp_path))
    assert meta['slack'] == {'slack': True, 'messageCount': 2}
    assert 'slack' not in meta['fork'] and 'slack' not in meta['parent']
    assert not any({'owner', 'activity'} & set(row) for row in meta.values())


def test_gateway_list_sessions_marks_live_delegate_children_running(tmp_path):
    _seed(tmp_path)
    with _store(tmp_path) as db:
        for sid in ('live', 'ended', 'stale'):
            seed_session(db, sid, 'subagent', cwd='/elsewhere', parent_session_id='parent',
                         model_config={'_delegate_from': 'parent'})
            seed_messages(db, sid, {'role': 'user', 'content': f'{sid} goal'})
        db.sessions.touch_activity('live', time.time(), description='tool running: terminal')
        db.sessions.touch_activity('ended', time.time(), description='receiving stream response')
        db.sessions.end('ended', 'agent_close')
        db.sessions.touch_activity('stale', time.time() - 3600, description='receiving stream response')
    meta = _listed_meta(_gateway(tmp_path), str(tmp_path))
    assert meta['live'].get('isRunning') is True
    assert 'isRunning' not in meta['ended'] and 'isRunning' not in meta['stale']
    assert 'isRunning' not in meta['parent']
    loaded = asyncio.run(_gateway(tmp_path, editor=True).load_session(
        cwd=str(tmp_path), session_id='live', mcp_servers=[]))
    assert loaded.field_meta['hermes']['isRunning'] is True


def test_gateway_load_session_replays_delegate_child_read_only(tmp_path):
    """A listed child opens observation-only from its stored transcript. The owner's
    ``session.resume`` refuses children, which surfaced as ``Internal error`` in the editor."""
    _seed(tmp_path)
    with _store(tmp_path) as db:
        seed_messages(db, 'child', {'role': 'assistant', 'content': 'child progress'})
    agent = _gateway(tmp_path, editor=True)
    resp = asyncio.run(agent.load_session(cwd=str(tmp_path), session_id='child', mcp_servers=[]))
    assert resp.field_meta == {'hermes': {'isSubagent': True, 'messageCount': 2, 'subagentRun': {}}}
    assert {sid for sid, _ in agent._conn.updates} == {'child'}
    kinds = [getattr(u, 'session_update', None) for _, u in agent._conn.updates]
    assert 'user_message_chunk' in kinds and 'agent_message_chunk' in kinds
    # A child is never adopted, so the editor cannot prompt it.
    assert 'child' not in getattr(agent, '_snapshots', {})


def test_gateway_list_sessions_honours_archive_filters(tmp_path):
    """``_meta.hermes.archivedOnly`` lists the archive view; ``includeArchived`` adds archived rows
    to the default list (the client's open-by-id search). Archived rows carry ``archived``."""
    _seed(tmp_path)
    with _store(tmp_path) as db:
        db.sessions.set_archived('parent', True)
    agent = _gateway(tmp_path)
    default = _listed_meta(agent, str(tmp_path))
    assert 'parent' not in default and 'child' not in default and 'fork' in default
    archived = _listed_meta(agent, str(tmp_path), hermes={'archivedOnly': True})
    # An archived parent brings its delegate child into the archive view with it.
    assert set(archived) == {'parent', 'child'}
    assert archived['parent']['archived'] is True and 'archived' not in archived['child']
    everything = _listed_meta(agent, str(tmp_path), hermes={'includeArchived': True})
    assert {'parent', 'child', 'fork', 'branch', 'slack'} <= set(everything)
    assert everything['parent']['archived'] is True and 'archived' not in everything['fork']
